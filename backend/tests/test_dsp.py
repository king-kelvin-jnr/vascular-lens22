import numpy as np
from app.dsp import POSVascularProcessor


def test_pos_extracts_exact_synthetic_heart_rate():
    fs = 30.0
    duration_s = 10.0
    t = np.arange(0, duration_s, 1.0 / fs)

    true_bpm = 78.0
    true_hz = true_bpm / 60.0
    resp_hz = 16.0 / 60.0

    rng = np.random.default_rng(42)
    # Simulate realistic skin reflectance: strong pulsatile absorption in Green channel
    pulse = np.sin(2 * np.pi * true_hz * t) + 0.35 * np.sin(4 * np.pi * true_hz * t)
    resp = 0.4 * np.sin(2 * np.pi * resp_hz * t)

    r = 165.0 + 0.25 * pulse + 0.15 * resp + rng.normal(0, 0.15, len(t))
    g = 128.0 + 1.15 * pulse + 0.35 * resp + rng.normal(0, 0.15, len(t))
    b = 104.0 + 0.45 * pulse + 0.20 * resp + rng.normal(0, 0.15, len(t))

    proc = POSVascularProcessor(target_fs=fs, window_seconds=10.0)
    for idx in range(len(t)):
        proc.push_sample(float(t[idx]), float(r[idx]), float(g[idx]), float(b[idx]), motion=0.001)

    snap = proc.compute_vitals()
    assert snap.ready is True
    assert abs(snap.bpm - true_bpm) <= 1.5, f"Expected ~{true_bpm} BPM, got {snap.bpm}"
    assert snap.sqi >= 70.0
    assert len(snap.waveform) > 50