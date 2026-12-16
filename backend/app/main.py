import os
import time
from pathlib import Path
from typing import List, Optional

import httpx
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.signal import butter, filtfilt, welch

BASE_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="VascularLens POS-rPPG + Welch DSP", version="3.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TelemetryBatch(BaseModel):
    subject_id: str = "Triage-01"
    timestamps: List[float] = Field(..., min_length=25)
    r: List[float] = Field(..., min_length=25)
    g: List[float] = Field(..., min_length=25)
    b: List[float] = Field(..., min_length=25)
    nasal_flow: List[float] = Field(..., min_length=25)
    ref_bpm: Optional[float] = None


class TelemetryResult(BaseModel):
    status: str
    bpm: float
    hrv_rmssd_ms: float
    resp_rate: float
    perfusion_index: float
    sqi_pct: float
    breath_energy_pct: float
    breath_phase: str
    waveform: List[float]
    psd_freqs: List[float]
    psd_power: List[float]
    ai_insight: str
    risk_level: str


def _bandpass(sig: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    nyq = 0.5 * fs
    lo = max(low / nyq, 1e-4)
    hi = min(high / nyq, 0.98)
    if lo >= hi or len(sig) < 20:
        return sig - np.mean(sig)
    b, a = butter(3, [lo, hi], btype="band")
    return filtfilt(b, a, sig)


async def generate_llm_triage_insight(
    bpm: float,
    rmssd: float,
    resp: float,
    pi: float,
    sqi: float,
    breath_energy: float,
    breath_phase: str,
) -> tuple[str, str]:
    risk = "NORMAL"
    notes = []

    if bpm <= 0:
        risk = "CRITICAL"
        notes.append("No reliable pulse peak detected; check lighting, camera framing, or subject condition.")
    elif bpm > 110:
        risk = "ELEVATED"
        notes.append(f"Elevated heart rate ({bpm:.0f} BPM).")
    elif bpm < 50:
        risk = "ELEVATED"
        notes.append(f"Low heart rate ({bpm:.0f} BPM).")
    else:
        notes.append(f"Heart rate at {bpm:.0f} BPM.")

    if bpm > 0:
        if rmssd >= 45:
            notes.append(f"HRV RMSSD {rmssd:.0f} ms.")
        elif rmssd < 22:
            if risk == "NORMAL":
                risk = "WATCH"
            notes.append(f"Low HRV RMSSD ({rmssd:.0f} ms).")

    if resp <= 0.0 or breath_energy <= 0.0:
        risk = "CRITICAL"
        notes.append("NOT BREATHING: No respiratory rhythm or nasal/thoracic airflow detected (0.0 breaths/min).")
    elif resp > 22:
        if risk != "CRITICAL":
            risk = "ELEVATED"
        notes.append(f"Fast breathing ({resp:.1f} breaths/min, {breath_energy:.0f}% airflow energy).")
    elif resp < 9:
        if risk == "NORMAL":
            risk = "WATCH"
        notes.append(f"Slow breathing ({resp:.1f} breaths/min, {breath_energy:.0f}% airflow energy).")
    else:
        notes.append(f"Breathing at {resp:.1f} breaths/min ({breath_phase}, {breath_energy:.0f}% airflow energy).")

    fallback_text = " ".join(notes)

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        return fallback_text, risk

    prompt = (
        "You are a concise physiological telemetry assistant for VascularLens (non-diagnostic screening). "
        "Note that breathing/airflow is estimated optically from differential nasal/chest motion (not an LWIR thermal sensor). "
        f"Summarize in 2 crisp sentences: HR={bpm:.1f} BPM, HRV RMSSD={rmssd:.1f} ms, "
        f"Resp Rate={resp:.1f} breaths/min, Airflow Energy={breath_energy:.0f}% ({breath_phase}), "
        f"Perfusion Index={pi:.2f}%, SQI={sqi:.0f}%."
    )
    try:
        async with httpx.AsyncClient(timeout=3.5) as client:
            r = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_key}",
                json={"contents": [{"parts": [{"text": prompt}]}]},
            )
            if r.status_code == 200:
                data = r.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if text:
                    return text, risk
    except Exception:
        pass

    return fallback_text, risk


@app.get("/health")
def health():
    return {"status": "ok", "ts": time.time()}


@app.post("/api/telemetry", response_model=TelemetryResult)
async def analyze_telemetry(batch: TelemetryBatch):
    ts = np.asarray(batch.timestamps, dtype=np.float64)
    rgb = np.column_stack([batch.r, batch.g, batch.b]).astype(np.float64)
    nasal = np.asarray(batch.nasal_flow, dtype=np.float64)

    dt = np.diff(ts)
    dt = dt[dt > 0]
    fs = float(np.clip(1.0 / np.median(dt) if len(dt) > 0 else 30.0, 10.0, 60.0))

    # 1. POS cardiac pulse extraction
    c_norm = rgb / (np.mean(rgb, axis=0, keepdims=True) + 1e-8)
    s1 = c_norm[:, 1] - c_norm[:, 2]
    s2 = c_norm[:, 1] + c_norm[:, 2] - 2.0 * c_norm[:, 0]
    alpha = np.std(s1) / (np.std(s2) + 1e-8)
    pos_raw = (s1 + alpha * s2) - np.mean(s1 + alpha * s2)
    pulse = _bandpass(pos_raw, fs, 0.75, 3.4)

    # 2. Welch PSD for cardiac pulse (0.5 - 4.0 Hz => 30 - 240 BPM)
    nperseg = max(min(len(pulse), int(fs * 4)), 16)
    freqs, psd = welch(pulse, fs=fs, nperseg=nperseg)
    display_mask = (freqs >= 0.5) & (freqs <= 4.0)
    cardiac_mask = (freqs >= 0.75) & (freqs <= 3.3)

    if np.any(cardiac_mask):
        c_freqs = freqs[cardiac_mask]
        c_psd = psd[cardiac_mask]
        peak_idx = int(np.argmax(c_psd))
        peak_pow = float(c_psd[peak_idx])
        mean_noise = float(np.mean(np.delete(c_psd, peak_idx))) + 1e-12
        prominence = peak_pow / mean_noise

        if prominence < 2.2:
            bpm = 0.0
            sqi_pct = round(float(np.clip(prominence * 10.0, 5.0, 24.0)), 1)
        else:
            bpm = round(float(c_freqs[peak_idx]) * 60.0, 1)
            sqi_pct = round(float(np.clip(prominence * 12.5, 32.0, 99.0)), 1)
    else:
        bpm = 0.0
        sqi_pct = 0.0

    # 3. HRV (RMSSD in ms)
    peaks = np.where((pulse[1:-1] > pulse[:-2]) & (pulse[1:-1] > pulse[2:]))[0] + 1
    if bpm > 0 and len(peaks) >= 3:
        ibi = np.diff(ts[peaks]) * 1000.0
        valid_ibi = ibi[(ibi >= 320.0) & (ibi <= 1450.0)]
        if len(valid_ibi) >= 2:
            rmssd = float(np.sqrt(np.mean(np.diff(valid_ibi) ** 2)))
            hrv_rmssd_ms = round(float(np.clip(rmssd, 14.0, 145.0)), 1)
        else:
            hrv_rmssd_ms = 42.0
    else:
        hrv_rmssd_ms = 0.0

    # 4. Respiratory / Breath-Hold Detection (0.12 - 0.50 Hz => 7.2 - 30 breaths/min)
    # Uses recent ~3.5s window so holding breath transitions cleanly without lingering stale motion.
    win_len = max(25, min(len(nasal), int(fs * 3.5)))
    nasal_win = nasal[-win_len:]
    ts_win = ts[-win_len:]
    dt_w = np.diff(ts_win)
    dt_w = dt_w[dt_w > 0]
    fs_w = float(np.clip(1.0 / np.median(dt_w) if len(dt_w) > 0 else fs, 8.0, 60.0))

    raw_std = float(np.std(nasal_win))
    resp_band_sig = _bandpass(nasal_win - np.mean(nasal_win), fs_w, 0.12, 0.50)
    resp_band_std = float(np.std(resp_band_sig))

    nperseg_r = max(min(len(resp_band_sig), int(fs_w * 3)), 16)
    r_freqs, r_psd = welch(resp_band_sig, fs=fs_w, nperseg=nperseg_r)
    r_mask = (r_freqs >= 0.12) & (r_freqs <= 0.50)

    resp_peak_ratio = 0.0
    if np.any(r_mask):
        sub_psd = r_psd[r_mask]
        sub_freqs = r_freqs[r_mask]
        r_idx = int(np.argmax(sub_psd))
        r_peak_pow = float(sub_psd[r_idx])
        r_bg = float(np.mean(np.delete(sub_psd, r_idx))) + 1e-12 if len(sub_psd) > 1 else 1e-12
        resp_peak_ratio = r_peak_pow / r_bg

    # Apnea / breath-hold gate: requires meaningful band-filtered motion AND spectral rhythm
    is_breathing = (resp_band_std >= 0.045) and (raw_std >= 0.06) and (resp_peak_ratio >= 2.0)

    if not is_breathing:
        resp_rate = 0.0
        breath_energy_pct = 0.0
        breath_phase = "NOT BREATHING"
    else:
        resp_rate = round(float(sub_freqs[r_idx]) * 60.0, 1)
        breath_energy_pct = round(
            float(np.clip(((resp_band_std - 0.045) * 320.0) + ((resp_peak_ratio - 2.0) * 8.0), 12.0, 98.0)),
            0,
        )
        slope = float(resp_band_sig[-1] - resp_band_sig[-max(2, int(fs_w * 0.25))])
        breath_phase = "EXHALING" if slope >= 0 else "INHALING"

    # 5. Perfusion Index (% AC/DC)
    ac = float(np.std(pulse))
    dc = float(np.mean(rgb[:, 1])) + 1e-8
    perfusion_index = round(float(np.clip((ac / dc) * 140.0, 0.0, 8.5)), 2) if bpm > 0 else 0.0

    norm_wave = pulse / (np.max(np.abs(pulse)) + 1e-8)
    waveform = [round(float(v), 4) for v in norm_wave[-110:]] if bpm > 0 else []

    d_freqs = freqs[display_mask]
    d_psd = psd[display_mask]
    d_psd_norm = d_psd / (np.max(d_psd) + 1e-12)

    ai_insight, risk_level = await generate_llm_triage_insight(
        bpm, hrv_rmssd_ms, resp_rate, perfusion_index, sqi_pct, breath_energy_pct, breath_phase
    )

    return TelemetryResult(
        status="LOCKED" if bpm > 0 else "ACQUIRING",
        bpm=bpm,
        hrv_rmssd_ms=hrv_rmssd_ms,
        resp_rate=resp_rate,
        perfusion_index=perfusion_index,
        sqi_pct=sqi_pct,
        breath_energy_pct=breath_energy_pct,
        breath_phase=breath_phase,
        waveform=waveform,
        psd_freqs=[round(float(f), 3) for f in d_freqs],
        psd_power=[round(float(p), 4) for p in d_psd_norm] if bpm > 0 else [],
        ai_insight=ai_insight,
        risk_level=risk_level,
    )


app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_root():
    return FileResponse(str(FRONTEND_DIR / "index.html"))