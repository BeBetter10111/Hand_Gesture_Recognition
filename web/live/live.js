"use strict";

const button = document.querySelector("#camera");
const video = document.querySelector("#preview");
const stage = document.querySelector("#stage");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const sentence = document.querySelector("#sentence");
const finishSentence = document.querySelector("#finish-sentence");
const undoSentence = document.querySelector("#undo-sentence");
const clearSentence = document.querySelector("#clear-sentence");
const error = document.querySelector("#error");
const overlay = document.querySelector("#hand-preview");
const overlayContext = overlay.getContext("2d");
const showLandmarks = document.querySelector("#show-landmarks");
const handSummary = document.querySelector("#hand-summary");
const imageFile = document.querySelector("#image-file");
const imageButton = document.querySelector("#test-image");
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d", { alpha: false });
let capture = null;
let imageRequest = null;
let stillPreview = null;
let previousSentence = null;
let activePrediction = null;
const sentenceEnd = /[.!?…]$/u;

function setStatus(state, message) {
    status.dataset.state = state;
    if (status.textContent !== message) status.textContent = message;
}

function syncSentenceControls() {
    const text = sentence.value.trimEnd();
    finishSentence.disabled = !text || sentenceEnd.test(text);
    clearSentence.disabled = !sentence.value;
    undoSentence.disabled = previousSentence === null;
}

function setSentence(text) {
    if (sentence.value !== text) {
        previousSentence = sentence.value;
        const { selectionStart, selectionEnd, selectionDirection } = sentence;
        const keepSelection = document.activeElement === sentence && selectionStart < sentence.value.length;
        sentence.value = text;
        if (keepSelection) sentence.setSelectionRange(selectionStart, selectionEnd, selectionDirection);
    }
    syncSentenceControls();
}

function discardPrediction() {
    activePrediction = null;
    results.querySelectorAll(".prediction-choice").forEach(choice => { choice.disabled = true; });
    const help = results.querySelector(".prediction-help");
    if (help) help.hidden = true;
}

function predictionText(prediction, sign) {
    const word = prediction.capitalize ? sign.charAt(0).toUpperCase() + sign.slice(1) : sign;
    return prediction.prefix + word;
}

function showPredictions(predictions) {
    const prefix = sentence.value + (sentence.value && !/\s$/u.test(sentence.value) ? " " : "");
    const prediction = { prefix, capitalize: !prefix.trim() || sentenceEnd.test(prefix.trimEnd()) };
    activePrediction = prediction;
    const best = predictions[0].sign;
    setSentence(predictionText(prediction, best));

    const list = document.createElement("ol");
    list.className = "predictions";
    for (const { sign, score } of predictions) {
        const item = document.createElement("li");
        const choice = document.createElement("button");
        choice.type = "button";
        choice.className = "prediction-choice";
        choice.setAttribute("aria-pressed", String(sign === best));
        const label = document.createElement("span");
        label.className = "prediction-label";
        const text = document.createElement("strong");
        text.textContent = sign;
        const probability = document.createElement("span");
        probability.className = "prediction-score";
        probability.textContent = `${(score * 100).toFixed(1)}%`;
        choice.setAttribute("aria-label", `Use ${sign} (${probability.textContent}) as the last word`);
        const meter = document.createElement("meter");
        meter.max = 1;
        meter.value = score;
        meter.setAttribute("aria-label", `${sign} model score`);
        label.append(text, probability);
        choice.append(label, meter);
        choice.addEventListener("click", () => {
            if (activePrediction !== prediction) return;
            setSentence(predictionText(prediction, sign));
            list.querySelectorAll(".prediction-choice").forEach(candidate => {
                candidate.setAttribute("aria-pressed", String(candidate === choice));
            });
        });
        item.append(choice);
        list.append(item);
    }
    const help = document.createElement("p");
    help.className = "prediction-help";
    help.textContent = "Choose a prediction to replace the last word.";
    results.replaceChildren(help, list);
}

function showResultMessage(message) {
    discardPrediction();
    const text = document.createElement("p");
    text.textContent = message;
    results.replaceChildren(text);
}

function drawHand(hand, connections) {
    const color = hand.side === "left" ? "#66e8ff" : "#ffba6b";
    const points = hand.points.map(point => point && [point[0] * overlay.width, point[1] * overlay.height]);
    overlayContext.beginPath();
    for (const [a, b] of connections) {
        if (!points[a] || !points[b]) continue;
        overlayContext.moveTo(...points[a]);
        overlayContext.lineTo(...points[b]);
    }
    overlayContext.strokeStyle = "#081217";
    overlayContext.lineWidth = 4;
    overlayContext.stroke();
    overlayContext.strokeStyle = color;
    overlayContext.lineWidth = 2;
    overlayContext.stroke();
    overlayContext.fillStyle = color;
    overlayContext.strokeStyle = "#081217";
    overlayContext.lineWidth = 2.5;
    overlayContext.font = "bold 11px system-ui";
    points.forEach((point, index) => {
        if (!point) return;
        const [x, y] = point;
        overlayContext.beginPath();
        overlayContext.arc(x, y, 3, 0, Math.PI * 2);
        overlayContext.stroke();
        overlayContext.fill();
        overlayContext.strokeText(index, x + 4, y - 4);
        overlayContext.fillText(index, x + 4, y - 4);
    });
}

function paintFrame(source, hands, connections) {
    if (overlay.width !== source.width || overlay.height !== source.height) {
        overlay.width = source.width;
        overlay.height = source.height;
    }
    overlayContext.drawImage(source, 0, 0);
    stage.dataset.active = "true";
    stage.dataset.view = "landmarks";
    handSummary.hidden = !showLandmarks.checked || !hands;
    if (handSummary.hidden) return;
    hands.forEach(hand => drawHand(hand, connections));
    const counts = hands.map(hand => `${hand.side === "left" ? "Left" : "Right"} ${hand.points.filter(Boolean).length}/21`);
    const summary = counts.length ? `${counts.join(" · ")} · Left cyan, right orange` : "No hand landmarks in this frame.";
    if (handSummary.textContent !== summary) handSummary.textContent = summary;
}

function clearPreview() {
    stage.dataset.active = "false";
    stage.dataset.view = "video";
    handSummary.hidden = true;
}

function frameSize(width, height, limit) {
    const scale = Math.min(1, limit / Math.max(width, height));
    return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
}

async function jpeg(source) {
    const blob = await new Promise(resolve => source.toBlob(resolve, "image/jpeg", .8));
    if (!blob) throw new Error("Could not read the image.");
    return blob;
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
    clearPreview();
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

async function sendFrames(session, { fps, size, hand_connections }) {
    [canvas.width, canvas.height] = frameSize(video.videoWidth, video.videoHeight, size);
    while (capture === session) {
        const stamp = performance.now();
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const frame = await jpeg(canvas);
        if (capture !== session) return;
        const event = await request("/frame", {
            body: frame,
            headers: { "Content-Type": "image/jpeg", "X-Camera-Session": session.token,
                       "X-Hand-Debug": showLandmarks.checked ? "1" : "0",
                       "X-Frame-Time": (stamp / 1000).toString() },
            signal: session.controller.signal,
        });
        if (capture !== session) return;
        setStatus(event.state, event.state === "signing" ? "Detecting a sign" :
            (event.hands ? "Ready to sign" : "Waiting for hands"));
        if (showLandmarks.checked && event.hand_landmarks) {
            // Draw the same captured pixels the server used, even when the webcam has advanced.
            paintFrame(canvas, event.hand_landmarks, hand_connections);
        }
        if (event.predictions?.length) showPredictions(event.predictions);
        await new Promise(resolve => setTimeout(resolve, Math.max(1, 1000 / fps - performance.now() + stamp)));
    }
}

async function start() {
    cancelImage();
    clearPreview();
    showResultMessage("Predictions appear after you finish a sign.");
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

function cancelImage() {
    imageRequest?.abort();
    imageRequest = null;
    stillPreview = null;
}

async function testImage(file) {
    stop();
    cancelImage();
    clearPreview();
    error.hidden = true;
    showResultMessage("Use the webcam to get predictions for signs in motion.");
    setStatus("starting", "Checking image");
    const controller = new AbortController();
    imageRequest = controller;
    let bitmap;
    try {
        bitmap = await createImageBitmap(file);
        if (imageRequest !== controller) return;
        const source = document.createElement("canvas");
        [source.width, source.height] = frameSize(bitmap.width, bitmap.height, 640);
        source.getContext("2d", { alpha: false }).drawImage(bitmap, 0, 0, source.width, source.height);
        stillPreview = { source, hands: null, connections: [] };
        paintFrame(source, null, []);
        const frame = await jpeg(source);
        const event = await request("/inspect-image", {
            body: frame, headers: { "Content-Type": "image/jpeg" }, signal: controller.signal,
        });
        if (imageRequest !== controller) return;
        stillPreview = { source, hands: event.hand_landmarks, connections: event.hand_connections };
        paintFrame(source, stillPreview.hands, stillPreview.connections);
        setStatus("ready", event.hand_landmarks.length ? "Image checked" : "No hands detected");
    } catch (reason) {
        if (imageRequest !== controller) return;
        setStatus("off", "Image check failed");
        error.textContent = reason.message;
        error.hidden = false;
    } finally {
        bitmap?.close();
    }
}

button.addEventListener("click", () => capture ? stop() : start());
sentence.addEventListener("input", () => {
    previousSentence = null;
    discardPrediction();
    syncSentenceControls();
});
finishSentence.addEventListener("click", () => {
    discardPrediction();
    setSentence(`${sentence.value.trimEnd()}.`);
});
undoSentence.addEventListener("click", () => {
    if (previousSentence === null) return;
    sentence.value = previousSentence;
    previousSentence = null;
    discardPrediction();
    syncSentenceControls();
});
clearSentence.addEventListener("click", () => {
    discardPrediction();
    setSentence("");
});
imageButton.addEventListener("click", () => imageFile.click());
imageFile.addEventListener("change", () => {
    const file = imageFile.files[0];
    imageFile.value = "";
    if (file) testImage(file);
});
showLandmarks.addEventListener("change", () => {
    if (stillPreview) {
        paintFrame(stillPreview.source, stillPreview.hands, stillPreview.connections);
    } else {
        stage.dataset.view = "video";
        handSummary.hidden = true;
    }
});
window.addEventListener("pagehide", () => { stop(); cancelImage(); });
button.disabled = false;
