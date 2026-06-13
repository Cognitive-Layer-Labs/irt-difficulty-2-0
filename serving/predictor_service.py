#!/usr/bin/env python3
"""
predictor_service.py — Human-calibrated difficulty sidecar (v2), drop-in for PoCW.

Honors the SAME contract the PoCW oracle already calls:
    POST /predict  {question, choices=[], answer="", theta=0.0}
                →  {a, b, c, d, p_correct, difficulty, discrimination}
    GET  /health

This is a 1PL model: it predicts human difficulty `b`. `a` is fixed to 1.0, `c=0`, `d=1`.
To swap it in: stop the old sidecar, run this on the same port (3001). No TypeScript changes.

    PYTHONPATH=../src OMP_NUM_THREADS=1 python3 predictor_service.py --port 3001
"""
from __future__ import annotations
import argparse, math, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    import uvicorn
except ImportError:
    print("[predictor_service] pip install fastapi uvicorn pydantic"); sys.exit(1)

from irt_difficulty import config as C
from irt_difficulty.models.predictor import DifficultyPredictor

MODEL_PATH = C.MODELS_DIR / "difficulty_predictor.joblib"

app = FastAPI(title="Difficulty Predictor Sidecar v2 (human-calibrated)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["POST", "GET"])
predictor: DifficultyPredictor | None = None


class PredictRequest(BaseModel):
    question: str
    choices: list[str] = []
    answer: str = ""          # NEW (optional): the model was trained on question+answer
    theta: float = 0.0


class PredictResponse(BaseModel):
    a: float
    b: float
    c: float
    d: float
    p_correct: float
    difficulty: str
    discrimination: str


def format_input(question: str, choices: list[str], answer: str) -> str:
    text = question.strip()
    if answer:
        text += f"\n\nAnswer: {answer.strip()}"
    elif choices:
        text += "\n" + " ".join(f"{l}) {c}" for l, c in zip("ABCDEFGH", choices))
    return text


def difficulty_label(b: float) -> str:
    # b is -logit(human accuracy); negative ⇒ easy. Thresholds on the human scale.
    if b < -3.0:  return "very easy"
    if b < -2.0:  return "easy"
    if b < -1.0:  return "medium"
    if b <  0.0:  return "hard"
    return "very hard"


@app.on_event("startup")
def _load():
    global predictor
    print(f"[predictor_service] loading {MODEL_PATH} …")
    predictor = DifficultyPredictor.load(MODEL_PATH)
    print("[predictor_service] model loaded (human-calibrated 1PL).")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": predictor is not None,
            "model": "human-calibrated-1PL-v2"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if predictor is None:
        raise HTTPException(503, "model not loaded")
    text = format_input(req.question, req.choices, req.answer)
    b = float(predictor.predict_text([text])[0])
    p_correct = 1.0 / (1.0 + math.exp(-(req.theta - b)))   # 1PL ICC
    return PredictResponse(
        a=1.0, b=b, c=0.0, d=1.0, p_correct=p_correct,
        difficulty=difficulty_label(b),
        discrimination="fixed (1PL)",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=3001)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
