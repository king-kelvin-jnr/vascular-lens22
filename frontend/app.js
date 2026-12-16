import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

const video = document.getElementById("video");
const overlayCanvas = document.getElementById("overlayCanvas");
const overlayCtx = overlayCanvas.getContext("2d");

const pulseCanvas = document.getElementById("pulseCanvas");
const pulseCtx = pulseCanvas.getContext("2d");
const psdCanvas = document.getElementById("psdCanvas");
const psdCtx = psdCanvas.getContext("2d");

const procCanvas = document.createElement("canvas");
procCanvas.width = 240;
procCanvas.height = 180;
const procCtx = procCanvas.getContext("2d", { willReadFrequently: true });

const boostCanvas = document.createElement("canvas");
boostCanvas.width = 320;
boostCanvas.height = 240;
const boostCtx = boostCanvas.getContext("2d", { willReadFrequently: true });

let stream = null;
let facingMode = "user";
let mirrored = true;
let heatVision = true;
let scanning = false;
let rafId = null;
let lastPost = 0;
let posting = false;
let latestTelemetry = null;

let landmarker = null;
let lastLandmarks = null;
let smoothedLandmarks = null;
let missingFaceFrames = 0;
let prevNasalVal = null;
let prevChestVal = null;
let prevBridgeVal = null;

const MAX_FRAMES = 210;
const buffer = { timestamps: [], r: [], g: [], b: [], nasal_flow: [] };

const els = {
  btnScan: document.getElementById("btnScan"),
  btnFlip: document.getElementById("btnFlip"),
  btnRecal: document.getElementById("btnRecal"),
  btnLogTriage: document.getElementById("btnLogTriage"),
  subjectInput: document.getElementById("subjectInput"),
  refBpm: document.getElementById("refBpm"),
  lockBadge: document.getElementById("lockBadge"),
  hudBanner: document.getElementById("hudBanner"),
  sqiText: document.getElementById("sqiText"),
  sqiBar: document.getElementById("sqiBar"),
  breathBadge: document.getElementById("breathBadge"),
  breathText: document.getElementById("breathText"),
  breathBar: document.getElementById("breathBar"),
  hrVal: document.getElementById("hrVal"),
  hrvVal: document.getElementById("hrvVal"),
  respVal: document.getElementById("respVal"),
  piVal: document.getElementById("piVal"),
  aiInsightText: document.getElementById("aiInsightText"),
  riskBadge: document.getElementById("riskBadge"),
  triageBody: document.getElementById("triageBody"),
};

const btnHeat = document.createElement("button");
btnHeat.id = "btnHeat";
btnHeat.type = "button";
btnHeat.className = "btn btn-dark";
btnHeat.textContent = "Heat Vision: ON";
els.btnRecal.insertAdjacentElement("afterend", btnHeat);

btnHeat.addEventListener("click", () => {
  heatVision = !heatVision;
  btnHeat.textContent = heatVision ? "Heat Vision: ON" : "Heat Vision: OFF";
});

async function initLandmarker() {
  if (landmarker) return landmarker;
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numFaces: 3,
      minFaceDetectionConfidence: 0.25,
      minFacePresenceConfidence: 0.25,
      minTrackingConfidence: 0.25,
    });
  } catch (err) {
    els.hudBanner.textContent = `Landmark engine error: ${err.message}`;
  }
  return landmarker;
}

function clearBuffer() {
  buffer.timestamps.length = 0;
  buffer.r.length = 0;
  buffer.g.length = 0;
  buffer.b.length = 0;
  buffer.nasal_flow.length = 0;
  prevNasalVal = null;
  prevChestVal = null;
  prevBridgeVal = null;
}

function resetToNoFace(msg) {
  clearBuffer();
  latestTelemetry = null;
  lastLandmarks = null;
  smoothedLandmarks = null;
  missingFaceFrames = 0;
  els.lockBadge.textContent = "NO FACE";
  els.lockBadge.classList.remove("locked");
  els.hudBanner.textContent = msg;
  els.hrVal.textContent = "--";
  els.hrvVal.textContent = "--";
  els.respVal.textContent = "--";
  els.piVal.textContent = "--";
  els.sqiText.textContent = "0.0%";
  els.sqiBar.style.width = "0%";
  els.breathBadge.textContent = "STANDBY";
  els.breathText.textContent = "0%";
  els.breathBar.style.width = "0%";
  els.riskBadge.textContent = "NO SUBJECT";
  els.aiInsightText.textContent = "Point camera anywhere at a person's face to begin vital & respiratory triage.";
  drawWaveform([]);
  drawPsd([], []);
}

async function startCameraScan() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  els.hudBanner.textContent = "Starting camera & free-frame face detector...";
  await initLandmarker();

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    video.srcObject = stream;
    video.classList.toggle("mirrored", mirrored);
    await video.play();

    scanning = true;
    els.btnScan.textContent = "Scanning Active";
    if (!rafId) frameLoop();
  } catch (err) {
    els.hudBanner.textContent = `Camera error: ${err.message}`;
  }
}

function buildLowLightBoostFrame() {
  boostCtx.drawImage(video, 0, 0, boostCanvas.width, boostCanvas.height);
  const img = boostCtx.getImageData(0, 0, boostCanvas.width, boostCanvas.height);
  const d = img.data;

  let avgLuma = 0;
  for (let i = 0; i < d.length; i += 16) {
    avgLuma += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  }
  avgLuma /= (d.length / 16);

  // Adaptive gain: stronger lift in dark rooms, gentle in normal light
  const gain = avgLuma < 55 ? 1.85 : avgLuma < 100 ? 1.4 : 1.08;
  for (let i = 0; i < d.length; i += 4) {
    d[i] = Math.min(255, d[i] * gain);
    d[i + 1] = Math.min(255, d[i + 1] * gain);
    d[i + 2] = Math.min(255, d[i + 2] * gain);
  }
  boostCtx.putImageData(img, 0, 0);
  procCtx.drawImage(boostCanvas, 0, 0, procCanvas.width, procCanvas.height);
}

function pickPrimaryFace(faces) {
  if (!faces || faces.length === 0) return null;
  // Choose the largest/closest face anywhere in the frame
  let best = faces[0];
  let bestArea = 0;
  for (const lm of faces) {
    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    for (let i = 0; i < lm.length; i += 8) {
      if (lm[i].x < minX) minX = lm[i].x;
      if (lm[i].x > maxX) maxX = lm[i].x;
      if (lm[i].y < minY) minY = lm[i].y;
      if (lm[i].y > maxY) maxY = lm[i].y;
    }
    const area = Math.max(0, maxX - minX) * Math.max(0, maxY - minY);
    if (area > bestArea) {
      bestArea = area;
      best = lm;
    }
  }
  return best;
}

function smoothLandmarks(rawLm) {
  if (!smoothedLandmarks || smoothedLandmarks.length !== rawLm.length) {
    smoothedLandmarks = rawLm.map((p) => ({ x: p.x, y: p.y, z: p.z || 0 }));
    return smoothedLandmarks;
  }
  const alpha = 0.45;
  for (let i = 0; i < rawLm.length; i++) {
    smoothedLandmarks[i].x += alpha * (rawLm[i].x - smoothedLandmarks[i].x);
    smoothedLandmarks[i].y += alpha * (rawLm[i].y - smoothedLandmarks[i].y);
  }
  return smoothedLandmarks;
}

function sampleBox(nx, ny, nw, nh) {
  const W = procCanvas.width;
  const H = procCanvas.height;
  const x0 = Math.max(0, Math.min(W - 4, Math.floor(nx * W)));
  const y0 = Math.max(0, Math.min(H - 4, Math.floor(ny * H)));
  const x1 = Math.max(x0 + 4, Math.min(W, Math.floor((nx + nw) * W)));
  const y1 = Math.max(y0 + 4, Math.min(H, Math.floor((ny + nh) * H)));
  const sw = x1 - x0;
  const sh = y1 - y0;

  const img = procCtx.getImageData(x0, y0, sw, sh).data;
  let r = 0, g = 0, b = 0, luma = 0, n = 0;
  for (let i = 0; i < img.length; i += 4) {
    const rv = img[i], gv = img[i + 1], bv = img[i + 2];
    r += rv;
    g += gv;
    b += bv;
    luma += 0.299 * rv + 0.587 * gv + 0.114 * bv;
    n++;
  }
  return { r: r / n, g: g / n, b: b / n, luma: luma / n };
}

function heatColor(t) {
  const v = Math.max(0, Math.min(1, t));
  if (v < 0.25) {
    const k = v / 0.25;
    return `rgba(${Math.round(30 + k * 20)}, ${Math.round(20 + k * 140)}, ${Math.round(120 + k * 135)}, 0.42)`;
  }
  if (v < 0.55) {
    const k = (v - 0.25) / 0.30;
    return `rgba(${Math.round(50 * (1 - k))}, ${Math.round(160 + k * 90)}, ${Math.round(255 * (1 - k) + 80 * k)}, 0.45)`;
  }
  if (v < 0.80) {
    const k = (v - 0.55) / 0.25;
    return `rgba(${Math.round(k * 255)}, ${Math.round(250 - k * 30)}, ${Math.round(80 * (1 - k))}, 0.48)`;
  }
  const k = (v - 0.80) / 0.20;
  return `rgba(255, ${Math.round(220 - k * 150)}, ${Math.round(k * 160)}, 0.52)`;
}

function drawOverlay(lm, breathEnergy, breathPhase, nasalFlux) {
  const w = (overlayCanvas.width = video.clientWidth || 640);
  const h = (overlayCanvas.height = video.clientHeight || 480);
  overlayCtx.clearRect(0, 0, w, h);

  if (!lm) {
    overlayCtx.strokeStyle = "rgba(245, 158, 11, 0.7)";
    overlayCtx.setLineDash([6, 6]);
    overlayCtx.lineWidth = 1.8;
    overlayCtx.strokeRect(w * 0.08, h * 0.08, w * 0.84, h * 0.84);
    overlayCtx.setLineDash([]);
    overlayCtx.fillStyle = "#fbbf24";
    overlayCtx.font = "bold 12px monospace";
    overlayCtx.fillText("SCANNING ANYWHERE IN FRAME — POINT AT FACE", 16, 24);
    return;
  }

  const mapPt = (p) => ({
    x: (mirrored ? 1 - p.x : p.x) * w,
    y: p.y * h,
  });

  const fh = mapPt(lm[151]);
  const lc = mapPt(lm[234]);
  const rc = mapPt(lm[454]);
  const nose = mapPt(lm[4]);
  const faceWidthPx = Math.max(48, Math.hypot(rc.x - lc.x, rc.y - lc.y));
  const roiBox = Math.max(18, faceWidthPx * 0.22);

  if (heatVision) {
    const grad = overlayCtx.createRadialGradient(nose.x, nose.y + 8, 4, nose.x, nose.y + 8, faceWidthPx * 0.85);
    const fluxNorm = Math.min(1, Math.abs(nasalFlux) * 14 + (breathEnergy / 100) * 0.45);
    grad.addColorStop(0, heatColor(0.5 + fluxNorm * 0.5));
    grad.addColorStop(0.55, heatColor(0.25 + fluxNorm * 0.45));
    grad.addColorStop(1, "rgba(15, 23, 42, 0)");
    overlayCtx.fillStyle = grad;
    overlayCtx.fillRect(0, 0, w, h);
  }

  overlayCtx.strokeStyle = "#38bdf8";
  overlayCtx.lineWidth = 2;
  overlayCtx.strokeRect(fh.x - roiBox * 1.1, fh.y - roiBox * 0.45, roiBox * 2.2, roiBox * 0.75);
  overlayCtx.strokeRect(lc.x + 4, lc.y - roiBox * 0.5, roiBox * 0.9, roiBox * 0.9);
  overlayCtx.strokeRect(rc.x - roiBox * 0.9 - 4, rc.y - roiBox * 0.5, roiBox * 0.9, roiBox * 0.9);

  const breathingNow = breathEnergy > 0;
  const ringColor = breathingNow ? "#10b981" : "#ef4444";
  const radius = Math.max(8, faceWidthPx * 0.08 + (breathingNow ? (breathEnergy / 100) * 8 : 0));

  overlayCtx.strokeStyle = ringColor;
  overlayCtx.lineWidth = 2.4;
  overlayCtx.beginPath();
  overlayCtx.arc(nose.x, nose.y + 6, radius, 0, Math.PI * 2);
  overlayCtx.stroke();

  overlayCtx.fillStyle = ringColor;
  overlayCtx.font = "bold 11px monospace";
  overlayCtx.fillText(breathingNow ? breathPhase : "NOT BREATHING", nose.x - 42, nose.y + radius + 16);
}

function drawWaveform(points) {
  const w = pulseCanvas.width;
  const h = pulseCanvas.height;
  pulseCtx.clearRect(0, 0, w, h);

  pulseCtx.strokeStyle = "#172236";
  pulseCtx.beginPath();
  pulseCtx.moveTo(0, h / 2);
  pulseCtx.lineTo(w, h / 2);
  pulseCtx.stroke();

  if (!points || points.length < 2) return;
  pulseCtx.strokeStyle = "#22d3ee";
  pulseCtx.lineWidth = 2.2;
  pulseCtx.beginPath();
  points.forEach((v, i) => {
    const x = (i / (points.length - 1)) * w;
    const y = h / 2 - v * (h * 0.38);
    if (i === 0) pulseCtx.moveTo(x, y);
    else pulseCtx.lineTo(x, y);
  });
  pulseCtx.stroke();
}

function drawPsd(freqs, power) {
  const w = psdCanvas.width;
  const h = psdCanvas.height;
  psdCtx.clearRect(0, 0, w, h);
  if (!freqs || freqs.length < 2) return;

  psdCtx.strokeStyle = "#a78bfa";
  psdCtx.fillStyle = "rgba(167, 139, 250, 0.16)";
  psdCtx.lineWidth = 2;
  psdCtx.beginPath();
  psdCtx.moveTo(0, h);
  freqs.forEach((_, i) => {
    const x = (i / (freqs.length - 1)) * w;
    const y = h - power[i] * (h * 0.85);
    psdCtx.lineTo(x, y);
  });
  psdCtx.lineTo(w, h);
  psdCtx.closePath();
  psdCtx.fill();
  psdCtx.stroke();
}

async function sendTelemetryBatch() {
  if (posting || !lastLandmarks || buffer.timestamps.length < 40) return;
  posting = true;
  try {
    const res = await fetch("/api/telemetry", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        subject_id: els.subjectInput.value || "Triage-01",
        timestamps: buffer.timestamps,
        r: buffer.r,
        g: buffer.g,
        b: buffer.b,
        nasal_flow: buffer.nasal_flow,
      }),
    });
    if (!res.ok || !lastLandmarks) return;
    const data = await res.json();
    latestTelemetry = data;

    els.hrVal.textContent = data.bpm > 0 ? data.bpm.toFixed(1) : "--";
    els.hrvVal.textContent = data.bpm > 0 ? data.hrv_rmssd_ms.toFixed(0) : "--";
    els.respVal.textContent = data.resp_rate > 0 ? data.resp_rate.toFixed(1) : "0.0";
    els.piVal.textContent = data.bpm > 0 ? `${data.perfusion_index.toFixed(2)}%` : "--";

    els.sqiText.textContent = `${data.sqi_pct.toFixed(1)}%`;
    els.sqiBar.style.width = `${data.sqi_pct}%`;

    els.breathBadge.textContent = data.breath_phase;
    els.breathText.textContent = `${data.breath_energy_pct}%`;
    els.breathBar.style.width = `${data.breath_energy_pct}%`;

    els.aiInsightText.textContent = data.ai_insight;
    els.riskBadge.textContent = `RISK: ${data.risk_level}`;

    drawWaveform(data.waveform);
    drawPsd(data.psd_freqs, data.psd_power);
  } catch (_) {
  } finally {
    posting = false;
  }
}

function frameLoop(nowMs = performance.now()) {
  rafId = requestAnimationFrame(frameLoop);
  if (!scanning || video.readyState < 2 || !landmarker) return;

  const nowSec = nowMs / 1000;
  buildLowLightBoostFrame();

  // Run landmark detection on low-light-boosted offscreen canvas so dark rooms still lock
  const det = landmarker.detectForVideo(boostCanvas, nowMs);
  const rawLm = pickPrimaryFace(det?.faceLandmarks);

  if (!rawLm) {
    missingFaceFrames++;
    // Hold lock briefly across 6 frames (~0.2s) during fast movement or dim flicker
    if (lastLandmarks && missingFaceFrames <= 6) {
      drawOverlay(
        lastLandmarks,
        latestTelemetry ? latestTelemetry.breath_energy_pct : 0,
        latestTelemetry ? latestTelemetry.breath_phase : "STANDBY",
        0
      );
      return;
    }
    resetToNoFace("No face detected anywhere in frame — move closer or add front light.");
    drawOverlay(null, 0, "STANDBY", 0);
    return;
  }

  missingFaceFrames = 0;
  const lm = smoothLandmarks(rawLm);
  lastLandmarks = lm;

  els.lockBadge.textContent = "FACE LOCKED";
  els.lockBadge.classList.add("locked");
  els.hudBanner.textContent = "Free-Position Face Lock Active (Low-Light Boost + rPPG + Nasal/Chest Airflow)";

  const fh = sampleBox(Math.max(0, lm[151].x - 0.06), Math.max(0, lm[151].y - 0.04), 0.12, 0.06);
  const lc = sampleBox(Math.max(0, lm[234].x - 0.02), Math.max(0, lm[234].y - 0.04), 0.07, 0.07);
  const rc = sampleBox(Math.max(0, lm[454].x - 0.05), Math.max(0, lm[454].y - 0.04), 0.07, 0.07);

  const bridge = sampleBox(Math.max(0, lm[6].x - 0.03), Math.max(0, lm[6].y - 0.02), 0.06, 0.05);
  const nasal = sampleBox(Math.max(0, lm[2].x - 0.04), Math.max(0, lm[2].y - 0.01), 0.08, 0.06);
  const chest = sampleBox(Math.max(0, lm[152].x - 0.12), Math.min(0.88, lm[152].y + 0.04), 0.24, 0.10);

  let diffFlow = 0;
  if (prevNasalVal !== null && prevChestVal !== null && prevBridgeVal !== null) {
    const dNasal = (nasal.luma - prevNasalVal) / 255.0;
    const dChest = (chest.luma - prevChestVal) / 255.0;
    const dBridge = (bridge.luma - prevBridgeVal) / 255.0;
    diffFlow = (dNasal - dBridge) * 0.65 + (dChest - dBridge * 0.6) * 0.35;
  }
  prevNasalVal = nasal.luma;
  prevChestVal = chest.luma;
  prevBridgeVal = bridge.luma;

  const r = 0.4 * fh.r + 0.3 * lc.r + 0.3 * rc.r;
  const g = 0.4 * fh.g + 0.3 * lc.g + 0.3 * rc.g;
  const b = 0.4 * fh.b + 0.3 * lc.b + 0.3 * rc.b;

  buffer.timestamps.push(nowSec);
  buffer.r.push(r);
  buffer.g.push(g);
  buffer.b.push(b);
  buffer.nasal_flow.push(diffFlow);

  if (buffer.timestamps.length > MAX_FRAMES) {
    buffer.timestamps.shift();
    buffer.r.shift();
    buffer.g.shift();
    buffer.b.shift();
    buffer.nasal_flow.shift();
  }

  drawOverlay(
    lm,
    latestTelemetry ? latestTelemetry.breath_energy_pct : 0,
    latestTelemetry ? latestTelemetry.breath_phase : "STANDBY",
    diffFlow
  );

  if (nowSec - lastPost >= 0.55) {
    lastPost = nowSec;
    sendTelemetryBatch();
  }
}

setInterval(() => {
  if (!scanning) return;
  const track = stream?.getVideoTracks?.()[0];
  if (!track || track.readyState !== "live" || video.paused) {
    startCameraScan();
  }
}, 2500);

els.btnScan.addEventListener("click", () => {
  clearBuffer();
  startCameraScan();
});

els.btnFlip.addEventListener("click", () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  mirrored = facingMode === "user";
  clearBuffer();
  startCameraScan();
});

els.btnRecal.addEventListener("click", () => {
  clearBuffer();
  els.hudBanner.textContent = "Buffer recalibrated — hold steady for 2 seconds...";
});

els.btnLogTriage.addEventListener("click", () => {
  if (!latestTelemetry || !lastLandmarks) return;
  const ref = parseFloat(els.refBpm.value);
  const delta = Number.isFinite(ref) ? `${(latestTelemetry.bpm - ref).toFixed(1)} BPM` : "N/A";
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${els.subjectInput.value || "Triage-01"}</td>
    <td>${latestTelemetry.risk_level}</td>
    <td>${latestTelemetry.bpm.toFixed(1)}</td>
    <td>${latestTelemetry.hrv_rmssd_ms.toFixed(0)}</td>
    <td>${latestTelemetry.resp_rate.toFixed(1)}</td>
    <td>${latestTelemetry.perfusion_index.toFixed(2)}%</td>
    <td>${latestTelemetry.sqi_pct.toFixed(1)}%</td>
    <td>${delta}</td>
  `;
  els.triageBody.prepend(tr);
});