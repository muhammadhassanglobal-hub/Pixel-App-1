"""
FastAPI Production Backend Server for VitalPulse SaMD Suite
Exposes REST endpoints for batch RGB time-series rPPG analysis (POS / CHROM / GREEN),
FACS micro-expression burst detection, and FDA/IMDRF SaMD Bland-Altman benchmarking.

Run locally with:
    uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
"""
from dataclasses import asdict
from typing import Dict, List
import numpy as np

try:
    from fastapi import FastAPI, HTTPException, UploadFile, File
    import cv2
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

from vitalpulse.rppg_engine import analyze_rppg_window, fuse_multi_roi_rgb
from vitalpulse.micro_expression_dl import LightweightNumpyGRU, detect_micro_expression_bursts
from vitalpulse.samd_validation import evaluate_bland_altman_and_errors
from vitalpulse.multimodal_v3 import analyze_apg_morphology_and_iptt, estimate_calibrated_spo2_ror
from vitalpulse.clinical_db_and_report import VitalPulseSQLiteStore, generate_clinical_scan_report_html


if HAS_FASTAPI:
    app = FastAPI(
        title="Pulvixo Health & AI Engine API",
        version="1.0.0",
        description="Contactless rPPG (POS/CHROM/GREEN), FACS Micro-Expression GRU, and FDA SaMD Benchmarking API",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class RPPGRequest(BaseModel):
        fps: float = Field(default=30.0, gt=5.0, le=240.0)
        algorithm: str = Field(default="POS", description="POS, CHROM, or GREEN")
        roi_rgb: Dict[str, List[List[float]]] = Field(
            description="Map of ROI name (forehead, left_cheek, right_cheek) to Nx3 RGB arrays"
        )

    class BenchmarkRequest(BaseModel):
        reference_ecg_bpm: List[float]
        predicted_rppg_bpm: List[float]

    class FACSSequenceRequest(BaseModel):
        fps: float = 30.0
        au_sequence: List[List[float]] = Field(description="Tx8 Action Unit activation matrix [0..1]")

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "engine": "Pulvixo v3.0"}

    @app.post("/api/v1/rppg/analyze")
    def api_analyze_rppg(req: RPPGRequest) -> Dict:
        roi_arrays = {k: np.asarray(v, dtype=np.float64) for k, v in req.roi_rgb.items() if len(v) >= 30}
        if not roi_arrays:
            raise HTTPException(status_code=400, detail="At least one ROI with >= 30 RGB frames is required.")
        fused_rgb, weights = fuse_multi_roi_rgb(roi_arrays, req.fps)
        est = analyze_rppg_window(fused_rgb, fps=req.fps, algorithm=req.algorithm)
        return {
            "algorithm": est.algorithm,
            "heart_rate_bpm": round(est.heart_rate_bpm, 2),
            "spectral_snr_db": round(est.spectral_snr_db, 2),
            "sdnn_ms": round(est.sdnn_ms, 2),
            "rmssd_ms": round(est.rmssd_ms, 2),
            "respiration_cpm": round(est.respiration_cpm, 2),
            "roi_fusion_weights": weights,
            "bvp_signal": est.bvp_signal.round(4).tolist(),
        }

    @app.post("/api/v1/facs/micro-expressions")
    def api_analyze_facs(req: FACSSequenceRequest) -> Dict:
        seq = np.asarray(req.au_sequence, dtype=np.float64)
        if seq.ndim != 2 or seq.shape[1] != 8:
            raise HTTPException(status_code=400, detail="au_sequence must have shape (T, 8).")
        bursts = detect_micro_expression_bursts(seq, fps=req.fps)
        gru = LightweightNumpyGRU()
        prob = gru.predict_burst_probability(seq)
        return {
            "gru_micro_burst_probability": round(prob, 4),
            "detected_bursts": [asdict(b) for b in bursts],
        }

    @app.post("/api/v1/samd/benchmark")
    def api_samd_benchmark(req: BenchmarkRequest) -> Dict:
        rep = evaluate_bland_altman_and_errors(
            np.asarray(req.reference_ecg_bpm),
            np.asarray(req.predicted_rppg_bpm),
        )
        return asdict(rep)


    db_store = VitalPulseSQLiteStore()

    class SaveSessionRequest(BaseModel):
        subject_id: str = "SUBJ-001"
        fitzpatrick_type: str = "III"
        metrics: Dict[str, float | str]

    @app.post("/api/v3/sessions")
    def api_save_session(req: SaveSessionRequest) -> Dict:
        saved = db_store.save_scan(req.subject_id, req.fitzpatrick_type, req.metrics)
        saved["integrity_verified"] = db_store.verify_scan_integrity(saved["scan_id"])
        return saved

    @app.get("/api/v3/sessions")
    def api_list_sessions() -> Dict:
        return {"sessions": db_store.list_recent_scans(25)}

    # --- Heavy AI GPU Endpoints (v2) ---
    _heavy_expr_model = None

    def _get_heavy_expr_model():
        nonlocal_holder = globals()
        if nonlocal_holder.get("_heavy_expr_model_instance") is None:
            from vitalpulse.heavy_ai_engine import HeavyExpressionAI
            nonlocal_holder["_heavy_expr_model_instance"] = HeavyExpressionAI()
        return nonlocal_holder["_heavy_expr_model_instance"]

    @app.get("/api/v2/ai/status")
    def ai_hardware_status() -> Dict:
        from vitalpulse.heavy_ai_engine import get_device
        return {"device": str(get_device()), "heavy_ai_ready": True}

    @app.post("/api/v2/ai/expression")
    async def api_heavy_expression(file: UploadFile = File(...)) -> Dict:
        """Upload a face image/frame (JPG/PNG) from Android APK or PC for ViT Deep Learning analysis."""
        contents = await file.read()
        arr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image file.")
        model = _get_heavy_expr_model()
        return model.predict_from_bgr(img_bgr)
