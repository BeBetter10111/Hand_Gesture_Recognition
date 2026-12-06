"""Print versions of the key packages and fail if something important is missing or wrong.

    python scripts/check_env.py           # run inside .venv-torch or .venv-tf
"""

from __future__ import annotations

import importlib
import platform
import sys

REQUIRED = ["numpy", "cv2", "mediapipe", "pandas", "pyarrow", "yaml"]
OPTIONAL = ["torch", "torchvision", "ultralytics", "tensorflow", "keras"]


def version(mod_name: str) -> str | None:
    try:
        mod = importlib.import_module(mod_name)
    except Exception as exc:  # noqa: BLE001 - report any import failure
        return None if isinstance(exc, ModuleNotFoundError) else f"IMPORT ERROR: {exc}"
    return getattr(mod, "__version__", "?")


def main() -> int:
    print(f"python   {sys.version.split()[0]}  ({platform.system()} {platform.machine()})")
    ok = sys.version_info[:2] == (3, 12)
    if not ok:
        print("  !! expected Python 3.12")

    for name in REQUIRED + OPTIONAL:
        v = version(name)
        if v is None:
            if name in REQUIRED:
                print(f"{name:<12} MISSING")
                ok = False
            continue
        print(f"{name:<12} {v}")
        if v.startswith("IMPORT ERROR"):
            ok = False

    import mediapipe as mp

    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
        print("  !! mediapipe has no solutions.holistic — install mediapipe==0.10.21")
        ok = False

    try:
        import torch

        print(f"torch threads {torch.get_num_threads()}, CUDA available: {torch.cuda.is_available()}")
    except ImportError:
        pass
    try:
        import tensorflow as tf

        print(f"tensorflow devices: {[d.device_type for d in tf.config.list_physical_devices()]}")
    except ImportError:
        pass

    print("ENV OK" if ok else "ENV PROBLEMS FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
