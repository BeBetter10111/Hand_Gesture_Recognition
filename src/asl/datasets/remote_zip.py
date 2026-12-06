"""Read single files out of a huge remote .zip with HTTP range requests.

ASL Citizen is one 46 GB zip. Python's `zipfile` only needs a seekable file object, so
this wraps a URL as one: opening the zip reads just the central directory (a few MB),
and extracting a member downloads only that member's bytes. This lets us fetch the
split CSVs and the videos of the chosen signs without downloading the whole archive.
Standard library only (urllib honours HTTPS_PROXY and SSL_CERT_FILE).
"""

from __future__ import annotations

import io
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


class HttpRangeFile(io.RawIOBase):
    """Seekable, read-only file object over an HTTP URL that supports `Range` requests."""

    def __init__(self, url: str, block_size: int = 1 << 20, retries: int = 4, timeout: float = 60):
        super().__init__()
        self.url, self.block_size, self.retries, self.timeout = url, block_size, retries, timeout
        self.pos = 0
        self._cache: dict[int, bytes] = {}  # block index -> bytes (small LRU-ish cache)
        req = urllib.request.Request(url, method="HEAD")
        with self._open(req) as r:
            if r.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise OSError(f"{url} does not support HTTP range requests")
            self.size = int(r.headers["Content-Length"])

    def _open(self, req):
        for attempt in range(self.retries + 1):
            try:
                return urllib.request.urlopen(req, timeout=self.timeout)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == self.retries:
                    raise
                time.sleep(2**attempt)

    def _fetch(self, start: int, end: int) -> bytes:
        """Bytes [start, end) from the server."""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with self._open(req) as r:
            data = r.read()
        if len(data) != end - start:
            raise OSError(f"short read: wanted {end - start} bytes, got {len(data)}")
        return data

    # --- io.RawIOBase interface ---------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        if n > 4 * self.block_size:  # big read (a video): stream it directly, no caching
            data = self._fetch(self.pos, self.pos + n)
        else:
            first, last = self.pos // self.block_size, (self.pos + n - 1) // self.block_size
            parts = []
            for b in range(first, last + 1):
                if b not in self._cache:
                    if len(self._cache) > 64:
                        self._cache.pop(next(iter(self._cache)))
                    start = b * self.block_size
                    self._cache[b] = self._fetch(start, min(start + self.block_size, self.size))
                parts.append(self._cache[b])
            off = self.pos - first * self.block_size
            data = b"".join(parts)[off : off + n]
        buf[:n] = data
        self.pos += n
        return n


def open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 16))


def extract_member(zf: zipfile.ZipFile, name: str, dest: Path) -> Path:
    """Extract one member to `dest` (a file path). Skips it if it already exists with the right size."""
    info = zf.getinfo(name)
    if dest.exists() and dest.stat().st_size == info.file_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with zf.open(info) as src, open(tmp, "wb") as out:
        shutil.copyfileobj(src, out, length=1 << 20)
    tmp.replace(dest)
    return dest
