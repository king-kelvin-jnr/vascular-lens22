from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.dsp import POSVascularProcessor

app = FastAPI(title="VascularLens Telemetry & Triage Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory active triage registry for live multi-patient clinician dashboard
TRIAGE_REGISTRY: dict[str, dict[str, Any]] = {}


class TriageRecord(BaseModel):
    session_id: str
    patient_label: str
    bpm: float
    rmssd_ms: float
    respiratory_rate: float
    perfusion_index: float
    sqi: float
    triage_level: str
    reference_bpm: float | None = None


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "vascular-lens"}


@app.get("/")
async def serve_frontend() -> FileResponse:
    frontend_path = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
    return FileResponse(frontend_path)


@app.get("/api/triage")
async def list_triage_sessions() -> dict[str, Any]:
    # Sort high-priority cases (ELEVATED, WATCH) to top of triage queue
    priority = {"ELEVATED": 0, "WATCH": 1, "NORMAL": 2, "LOW_SQI": 3, "CALIBRATING": 4}
    records = sorted(
        TRIAGE_REGISTRY.values(),
        key=lambda r: (priority.get(r["triage_level"], 5), r["updated_at"]),
    )
    return {"count": len(records), "sessions": records}


@app.post("/api/triage/checkin")
async def save_triage_checkin(record: TriageRecord) -> dict[str, Any]:
    error_delta = (
        round(record.bpm - record.reference_bpm, 1)
        if record.reference_bpm and record.reference_bpm > 0
        else None
    )
    entry = {
        **record.model_dump(),
        "error_delta_bpm": error_delta,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    TRIAGE_REGISTRY[record.session_id] = entry
    return {"saved": True, "entry": entry}


@app.websocket("/ws/telemetry/{session_id}")
async def telemetry_socket(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    processor = POSVascularProcessor(target_fs=30.0, window_seconds=10.0)
    frame_counter = 0

    try:
        while True:
            payload = await websocket.receive_json()
            if payload.get("type") == "reset":
                processor = POSVascularProcessor(target_fs=30.0, window_seconds=10.0)
                frame_counter = 0
                await websocket.send_json({"type": "reset_ack"})
                continue

            ts = float(payload["t"])
            r = float(payload["r"])
            g = float(payload["g"])
            b = float(payload["b"])
            motion = float(payload.get("motion", 0.0))
            patient_label = str(payload.get("patient_label", f"Subject-{session_id[:4].upper()}"))

            processor.push_sample(ts, r, g, b, motion)
            frame_counter += 1

            # Emit updated spectral & HRV vitals every 6 frames (~5 Hz UI refresh)
            if frame_counter % 6 == 0:
                snapshot = processor.compute_vitals()
                data = asdict(snapshot)
                data["type"] = "vitals"
                await websocket.send_json(data)

                if snapshot.ready:
                    TRIAGE_REGISTRY[session_id] = {
                        "session_id": session_id,
                        "patient_label": patient_label,
                        "bpm": snapshot.bpm,
                        "rmssd_ms": snapshot.rmssd_ms,
                        "respiratory_rate": snapshot.respiratory_rate,
                        "perfusion_index": snapshot.perfusion_index,
                        "sqi": snapshot.sqi,
                        "triage_level": snapshot.triage_level,
                        "error_delta_bpm": TRIAGE_REGISTRY.get(session_id, {}).get("error_delta_bpm"),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
            await asyncio.sleep(0)
    except WebSocketDisconnect:
        pass