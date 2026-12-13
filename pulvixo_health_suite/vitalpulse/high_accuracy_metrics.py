"""
Pulvixo v4.0 — High-Accuracy Camera-Verified Biometric & Ergonomic Metrics
Replaces unreliable camera proxies (SpO2, cuffless BP, APG/iPTT) with 8 high-accuracy metrics:
1. Heart Rate (BPM) + Heart Rate Zone (Resting / Light / Fat Burn / Cardio / Peak)
2. Mean Inter-Beat Interval (Mean IBI in ms)
3. HRV pNN50 (%) & RMSSD (ms) from 250 Hz Cubic-Spline peaks
4. Pulse Rhythm Regularity / Stability Index (%)
5. Blink Rate (Blinks/min) & Eye Fatigue (PERCLOS %)
6. Head Posture & Neck Tilt Ergonomics (Yaw / Pitch / Roll)
7. Stillness / Motion Stability Score (%)
8. Lighting Adequacy & Signal Quality Index (SQI %)
"""
from typing import Dict, Tuple
import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline


def classify_hr_zone(hr_bpm: float, age: int = 30) -> str:
    if hr_bpm <= 0:
        return "Standby"
    max_hr = max(140.0, 220.0 - age)
    pct = hr_bpm / max_hr
    if hr_bpm < 60.0:
        return "Low / Athletic Rest"
    if pct < 0.55:
        return "Resting Normal"
    if pct < 0.65:
        return "Light Activity"
    if pct < 0.75:
        return "Fat Burn Zone"
    if pct < 0.85:
        return "Cardio Zone"
    return "Peak Effort"


def compute_high_accuracy_pulse_metrics(bvp: np.ndarray, fps: float = 30.0) -> Dict[str, float]:
    """
    Computes Mean IBI (ms), RMSSD (ms), SDNN (ms), pNN50 (%), and Rhythm Regularity (%)
    using 250 Hz CubicSpline upsampling for sub-frame peak precision.
    """
    if len(bvp) < int(3 * fps) or float(np.std(bvp)) < 1e-8:
        return {
            "mean_ibi_ms": 0.0,
            "rmssd_ms": 0.0,
            "sdnn_ms": 0.0,
            "pnn50_percent": 0.0,
            "rhythm_regularity_percent": 0.0,
        }

    upsample_hz = 250.0
    t_orig = np.arange(len(bvp), dtype=np.float64) / fps
    t_dense = np.arange(0.0, t_orig[-1], 1.0 / upsample_hz)
    bvp_dense = CubicSpline(t_orig, bvp)(t_dense)

    min_dist = max(1, int(0.33 * upsample_hz))
    peaks, _ = signal.find_peaks(bvp_dense, distance=min_dist, prominence=0.35 * np.std(bvp_dense))
    if len(peaks) < 3:
        return {
            "mean_ibi_ms": 0.0,
            "rmssd_ms": 0.0,
            "sdnn_ms": 0.0,
            "pnn50_percent": 0.0,
            "rhythm_regularity_percent": 0.0,
        }

    ibi_ms = np.diff(peaks) * (1000.0 / upsample_hz)
    valid = ibi_ms[(ibi_ms >= 320.0) & (ibi_ms <= 1450.0)]
    if len(valid) < 2:
        return {
            "mean_ibi_ms": 0.0,
            "rmssd_ms": 0.0,
            "sdnn_ms": 0.0,
            "pnn50_percent": 0.0,
            "rhythm_regularity_percent": 0.0,
        }

    mean_ibi = float(np.mean(valid))
    sdnn = float(np.std(valid, ddof=1))
    diffs = np.abs(np.diff(valid))
    rmssd = float(np.sqrt(np.mean(diffs ** 2))) if len(diffs) > 0 else 0.0
    pnn50 = float(100.0 * np.mean(diffs > 50.0)) if len(diffs) > 0 else 0.0
    cv_pct = (sdnn / max(mean_ibi, 1.0)) * 100.0
    regularity = float(np.clip(100.0 - cv_pct * 2.2, 20.0, 99.5))

    return {
        "mean_ibi_ms": round(mean_ibi, 1),
        "rmssd_ms": round(rmssd, 1),
        "sdnn_ms": round(sdnn, 1),
        "pnn50_percent": round(pnn50, 1),
        "rhythm_regularity_percent": round(regularity, 1),
    }


def evaluate_lighting_quality(frame_bgr: np.ndarray) -> Tuple[float, str]:
    """Evaluates mean luminance (0-255) to verify optimal lighting for rPPG."""
    luma = float(np.mean(frame_bgr))
    if luma < 55.0:
        return round(luma, 1), "Too Dark"
    if luma > 215.0:
        return round(luma, 1), "Overexposed"
    return round(luma, 1), "Optimal"


def evaluate_head_posture(head_pose_deg: Tuple[float, float, float]) -> str:
    yaw, pitch, roll = head_pose_deg
    if abs(roll) > 14.0:
        return f"Neck Tilted ({roll:+.0f} deg)"
    if abs(yaw) > 18.0:
        return f"Face Turned ({yaw:+.0f} deg)"
    if pitch < -15.0:
        return f"Looking Down ({pitch:+.0f} deg)"
    if pitch > 18.0:
        return f"Looking Up ({pitch:+.0f} deg)"
    return "Aligned / Good"


def compute_stillness_score(motion_series: np.ndarray) -> float:
    if len(motion_series) < 5:
        return 100.0
    avg_mot = float(np.mean(np.abs(motion_series)))
    return round(float(np.clip(100.0 - avg_mot * 120.0, 5.0, 100.0)), 1)
