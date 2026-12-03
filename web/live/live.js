"use strict";

const button = document.querySelector("#camera");
const video = document.querySelector("#preview");
const stage = document.querySelector("#stage");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const error = document.querySelector("#error");
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d", { alpha: false });
let capture = null;

function setStatus(state, message) {
    status.dataset.state = state;
    if (status.textContent !== message) status.textContent = message;
}

function showPredictions(predictions) {
    const list = document.createElement("ol");
    list.className = "predictions";
    for (const { sign, score } of predictions) {
        const item = document.createElement("li");
        const label = document.createElement("div");
        label.className = "prediction-label";
        const text = document.createElement("strong");
        text.textContent = sign;
        const probability = document.createElement("span");
        probability.className = "prediction-score";
        probability.textContent = `${(score * 100).toFixed(1)}%`;
        const meter = document.createElement("meter");
        meter.max = 1;
        meter.value = score;
        meter.setAttribute("aria-label", `${sign} model score`);
        label.append(text, probability);
        item.append(label, meter);
        list.append(item);
    }
    results.replaceChildren(list);
}

async function request(path, options = {}) {
    const response = await fetch(path, { method: "POST", ...options });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    return data;
}

function release(session) {
    if (session.token) {
        request("/stop", { headers: { "X-Camera-Session": session.token }, keepalive: true }).catch(() => {});
    }
    if (session.stream) session.stream.getTracks().forEach(track => track.stop());
}

function stop() {
    if (!capture) return;
    const session = capture;
    capture = null;
    session.controller.abort();
    release(session);
    video.srcObject = null;
    stage.dataset.active = "false";
    button.dataset.active = "false";
    button.textContent = "Start camera";
    setStatus("off", "Camera off");
}

function fail(session, reason) {
    if (capture !== session) return;
    stop();
    error.textContent = reason;
    error.hidden = false;
}

async function sendFrames(session, { fps, size }) {
    const scale = Math.min(1, size / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    while (capture === session) {
        const stamp = performance.now();
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const frame = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .8));
        if (capture !== session) return;
        if (!frame) throw new Error("Could not read a camera frame.");
        const event = await request("/frame", {
            body: frame,
            headers: { "Content-Type": "image/jpeg", "X-Camera-Session": session.token,
                       "X-Frame-Time": (stamp / 1000).toString() },
            signal: session.controller.signal,
        });
        if (capture !== session) return;
        setStatus(event.state, event.state === "signing" ? "Detecting a sign" :
            (event.hands ? "Ready to sign" : "Waiting for hands"));
        if (event.predictions) showPredictions(event.predictions);
        await new Promise(resolve => setTimeout(resolve, Math.max(1, 1000 / fps - performance.now() + stamp)));
    }
}

async function start() {
    const session = { controller: new AbortController(), token: null, stream: null };
    capture = session;
    error.hidden = true;
    button.dataset.active = "true";
    button.textContent = "Stop camera";
    setStatus("starting", "Starting camera");
    try {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("Open the webcam demo from its localhost address.");
        session.stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 24 } }, audio: false,
        });
        if (capture !== session) { release(session); return; }
        session.stream.getVideoTracks()[0].addEventListener("ended", () => fail(session, "The camera disconnected."));
        video.srcObject = session.stream;
        await video.play();
        if (capture !== session) return;
        button.disabled = true;
        let settings;
        try {
            settings = await request("/start");
        } finally {
            button.disabled = false;
        }
        session.token = settings.session;
        if (capture !== session) { release(session); return; }
        stage.dataset.active = "true";
        await sendFrames(session, settings);
    } catch (reason) {
        const message = reason.name === "NotAllowedError" ? "Allow camera access in your browser and try again." :
            reason.name === "NotFoundError" ? "No webcam was found." : reason.message;
        fail(session, message);
    }
}

button.addEventListener("click", () => capture ? stop() : start());
window.addEventListener("pagehide", stop);
button.disabled = false;
