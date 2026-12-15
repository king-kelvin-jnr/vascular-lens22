from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy import signal


@dataclass
class VitalsSnapshot:
    ready: bool
    calibration_progress: float
    bpm: float
    rmssd_ms: float
    sdnn_ms: float
    respiratory_rate: float
    breath_energy: float
    breath_state: str
    perfusion_index: float
    stress_index: float
    sqi: float
    status: str
    triage_level: str
    waveform: list[float]
    fft_freqs: list[float]
    fft_power: list[float]


class POSVascularProcessor:
    def __init__(self, target_fs: float = 30.0, window_seconds: float = 10.0) -> None:
        self.target_fs = target_fs
        self.max_samples = int(target_fs * window_seconds)
        self.timestamps: deque[float] = deque(maxlen=self.max_samples)
        self.rgb_buffer: deque[tuple[float, float, float]] = deque(maxlen=self.max_samples)
        self.motion_buffer: deque[float] = deque(maxlen=self.max_samples)

    def reset(self) -> None:
        self.timestamps.clear()
        self.rgb_buffer.clear()
        self.motion_buffer.clear()

    def push_sample(self, timestamp_s: float, r: float, g: float, b: float, motion: float = 0.0) -> None:
        if self.timestamps and timestamp_s <= self.timestamps[-1]:
            return
        if r <= 1.0 or g <= 1.0 or b <= 1.0:
            return
        self.timestamps.append(timestamp_s)
        self.rgb_buffer.append((r, g, b))
        self.motion_buffer.append(motion)

    def _resample_uniform(self) -> tuple[np.ndarray, float]:
        ts = np.asarray(self.timestamps, dtype=np.float64)
        rgb = np.asarray(self.rgb_buffer, dtype=np.float64)
        duration = ts[-1] - ts[0]
        if duration < 3.0 or len(ts) < 45:
            return np.empty((0, 3)), self.target_fs
        effective_fs = float(np.clip((len(ts) - 1) / duration, 15.0, 60.0))
        num_uniform = int(np.floor(duration * effective_fs))
        uniform_t = np.linspace(ts[0], ts[-1], num_uniform)
        uniform_rgb = np.column_stack([np.interp(uniform_t, ts, rgb[:, ch]) for ch in range(3)])
        return uniform_rgb, effective_fs

    def _compute_pos_signal(self, rgb: np.ndarray, fs: float) -> np.ndarray:
        n = len(rgb)
        win = max(24, int(round(1.6 * fs)))
        if n <= win:
            return np.zeros(n, dtype=np.float64)
        h = np.zeros(n, dtype=np.float64)
        for start in range(0, n - win + 1):
            end = start + win
            seg = rgb[start:end]
            mean_rgb = np.where(np.mean(seg, axis=0) < 1e-6, 1.0, np.mean(seg, axis=0))
            c_norm = (seg / mean_rgb) - 1.0
            r_n, g_n, b_n = c_norm[:, 0], c_norm[:, 1], c_norm[:, 2]
            s1 = g_n - b_n
            s2 = g_n + b_n - 2.0 * r_n
            std_s2 = np.std(s2)
            alpha = (np.std(s1) / std_s2) if std_s2 > 1e-8 else 0.0
            p = s1 + alpha * s2
            h[start:end] += (p - np.mean(p))
        return h

    @staticmethod
    def _bandpass(sig: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
        nyq = 0.5 * fs
        low = max(0.05 / nyq, low_hz / nyq)
        high = min(0.95, high_hz / nyq)
        if low >= high or len(sig) < 24:
            return sig
        b, a = signal.butter(order, [low, high], btype="bandpass")
        padlen = min(len(sig) - 1, 3 * max(len(a), len(b)))
        return signal.filtfilt(b, a, sig, padlen=padlen)

    def compute_vitals(self) -> VitalsSnapshot:
        min_calib_seconds = 5.0
        if len(self.timestamps) < 2:
            return self._empty_snapshot(0.0, "Waiting for facial lock...")

        elapsed = self.timestamps[-1] - self.timestamps[0]
        progress = float(np.clip(elapsed / min_calib_seconds, 0.0, 1.0))
        if elapsed < min_calib_seconds:
            return self._empty_snapshot(progress, f"Calibrating baseline ({int(progress * 100)}%)...")

        rgb, fs = self._resample_uniform()
        if len(rgb) < int(4.5 * fs):
            return self._empty_snapshot(progress, "Stabilizing frame rate...")

        # 1. POS Cardiac Waveform (42 - 210 BPM)
        raw_pos = self._compute_pos_signal(rgb, fs)
        pulse_wave = self._bandpass(raw_pos, fs, 0.70, 3.50, order=4)
        wave_std = float(np.std(pulse_wave))
        norm_wave = (pulse_wave / wave_std) if wave_std > 1e-8 else pulse_wave

        # 2. Welch PSD for Heart Rate
        nperseg = min(len(pulse_wave), int(round(6.0 * fs)))
        freqs, psd = signal.welch(pulse_wave, fs=fs, nperseg=nperseg, nfft=max(512, nperseg * 4))
        cardiac_mask = (freqs >= 0.70) & (freqs <= 3.50)
        c_freqs, c_psd = freqs[cardiac_mask], psd[cardiac_mask]

        if len(c_freqs) == 0 or np.sum(c_psd) <= 1e-12:
            return self._empty_snapshot(1.0, "Low signal — face steady daylight")

        peak_idx = int(np.argmax(c_psd))
        peak_freq = float(c_freqs[peak_idx])
        if 0 < peak_idx < len(c_psd) - 1:
            y0, y1, y2 = np.log(np.maximum(c_psd[peak_idx - 1 : peak_idx + 2], 1e-15))
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                peak_freq += delta * float(c_freqs[1] - c_freqs[0])

        bpm = float(np.clip(peak_freq * 60.0, 42.0, 210.0))

        # 3. Signal Quality Index (SQI)
        in_band = (c_freqs >= peak_freq - 0.20) & (c_freqs <= peak_freq + 0.20)
        snr_ratio = float(np.sum(c_psd[in_band]) / np.sum(c_psd))
        recent_motion = float(np.mean(list(self.motion_buffer)[-int(2 * fs):])) if self.motion_buffer else 0.0
        motion_penalty = float(np.clip(recent_motion * 25.0, 0.0, 0.45))
        sqi = float(np.clip((snr_ratio * 2.35) - motion_penalty, 0.0, 1.0))
        sqi_pct = round(sqi * 100.0, 1)
        is_locked = sqi >= 0.45

        # 4. HRV (RMSSD & SDNN) + Autonomic Load Index (0-100 scale)
        rmssd_ms, sdnn_ms, stress_index = 0.0, 0.0, 0.0
        if is_locked:
            min_dist = max(1, int(round(0.40 * fs)))
            peaks, _ = signal.find_peaks(norm_wave, distance=min_dist, prominence=0.45)
            if len(peaks) >= 4:
                ibi_ms = np.diff(peaks) * (1000.0 / fs)
                valid_ibi = ibi_ms[(ibi_ms >= 380.0) & (ibi_ms <= 1400.0)]
                if len(valid_ibi) >= 3:
                    diff_ibi = np.diff(valid_ibi)
                    rmssd_ms = float(np.clip(np.sqrt(np.mean(diff_ibi ** 2)), 8.0, 180.0))
                    sdnn_ms = float(np.clip(np.std(valid_ibi), 8.0, 180.0))
                    hr_factor = np.clip((bpm - 55.0) / 65.0, 0.0, 1.0)
                    hrv_factor = np.clip(1.0 - ((rmssd_ms - 15.0) / 85.0), 0.0, 1.0)
                    stress_index = float(np.clip((0.55 * hrv_factor + 0.45 * hr_factor) * 100.0, 5.0, 99.0))

        # 5. Respiratory Rate + Breath Energy (0-100%) + Breath State
        green_norm = (rgb[:, 1] / max(float(np.mean(rgb[:, 1])), 1e-6)) - 1.0
        resp_wave = self._bandpass(green_norm, fs, 0.15, 0.45, order=2)
        recent_resp = resp_wave[-int(3.0 * fs):]
        resp_amplitude = float(np.std(recent_resp))
        breath_energy = float(np.clip((resp_amplitude / 0.0045) * 100.0, 0.0, 100.0))

        if breath_energy < 22.0:
            respiratory_rate = 0.0
            breath_state = "PAUSED"
        else:
            breath_state = "ACTIVE"
            seg_resp = resp_wave[-int(6.0 * fs):] if len(resp_wave) >= int(6.0 * fs) else resp_wave
            r_freqs, r_psd = signal.welch(seg_resp, fs=fs, nperseg=len(seg_resp), nfft=512)
            r_mask = (r_freqs >= 0.15) & (r_freqs <= 0.45)
            if np.any(r_mask) and np.sum(r_psd[r_mask]) > 0:
                resp_hz = float(r_freqs[r_mask][int(np.argmax(r_psd[r_mask]))])
                respiratory_rate = float(np.clip(resp_hz * 60.0, 9.0, 27.0))
            else:
                respiratory_rate = 0.0
                breath_state = "PAUSED"

        # 6. Perfusion Index (AC/DC %)
        green_dc = max(float(np.mean(rgb[:, 1])), 1.0)
        green_ac_band = self._bandpass(rgb[:, 1], fs, 0.70, 3.50, order=3)
        ac_ptp = float(np.percentile(green_ac_band, 95) - np.percentile(green_ac_band, 5))
        perfusion_index = float(np.clip((ac_ptp / green_dc) * 100.0, 0.05, 12.0))

        triage_level, status_msg = self._classify_triage(bpm, rmssd_ms, respiratory_rate, sqi, recent_motion)

        vis_mask = (freqs >= 0.5) & (freqs <= 4.0)
        vis_freqs = [round(float(x), 2) for x in freqs[vis_mask]]
        max_p = max(float(np.max(psd[vis_mask])), 1e-12) if np.any(vis_mask) else 1.0
        vis_power = [round(float(x / max_p), 4) for x in psd[vis_mask]]

        return VitalsSnapshot(
            ready=is_locked,
            calibration_progress=1.0,
            bpm=round(bpm, 1) if is_locked else 0.0,
            rmssd_ms=round(rmssd_ms, 1) if is_locked else 0.0,
            sdnn_ms=round(sdnn_ms, 1) if is_locked else 0.0,
            respiratory_rate=round(respiratory_rate, 1) if is_locked else 0.0,
            breath_energy=round(breath_energy, 0),
            breath_state=breath_state if is_locked else "LOW_SIGNAL",
            perfusion_index=round(perfusion_index, 2) if is_locked else 0.0,
            stress_index=round(stress_index, 0) if is_locked else 0.0,
            sqi=sqi_pct,
            status=status_msg,
            triage_level=triage_level,
            waveform=[round(float(v), 3) for v in norm_wave[-150:]],
            fft_freqs=vis_freqs,
            fft_power=vis_power,
        )

    @staticmethod
    def _classify_triage(bpm: float, rmssd: float, resp: float, sqi: float, motion: float) -> tuple[str, str]:
        if motion > 0.018:
            return "HOLD", "Head motion detected — hold still"
        if sqi < 0.45:
            return "LOW_SQI", "Locking SNR — face steady light & hold still"
        if resp == 0.0:
            return "BREATH_HOLD", "Breath hold detected — resume breathing to update rate"
        if bpm > 115.0 or bpm < 48.0 or resp > 23.0:
            return "ELEVATED", "Elevated cardiopulmonary rate — prioritize check"
        if 0.0 < rmssd < 18.0 and bpm > 95.0:
            return "WATCH", "Low HRV + elevated pulse — monitor closely"
        return "NORMAL", "Stable arterial perfusion lock"

    @staticmethod
    def _empty_snapshot(progress: float, status: str) -> VitalsSnapshot:
        return VitalsSnapshot(
            ready=False,
            calibration_progress=round(progress, 2),
            bpm=0.0,
            rmssd_ms=0.0,
            sdnn_ms=0.0,
            respiratory_rate=0.0,
            breath_energy=0.0,
            breath_state="CALIBRATING",
            perfusion_index=0.0,
            stress_index=0.0,
            sqi=0.0,
            status=status,
            triage_level="CALIBRATING",
            waveform=[],
            fft_freqs=[],
            fft_power=[],
        )