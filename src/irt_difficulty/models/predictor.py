"""
The predictor branch: frozen embeddings → regularized head → human difficulty b.

LLM-FREE by design. Two heads available (Ridge default, XGBoost-reg alternative); choose by CV.
Inference is response-free (text → b).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import joblib

from sklearn.linear_model import Ridge

from irt_difficulty import config as C


def make_head(kind: str = "ridge", alpha: float = 10.0):
    """Return an unfitted regressor for embeddings → b.

    Note: bge embeddings are already L2-normalized, so we do NOT StandardScale
    (near-zero-variance dims would blow up). Ridge handles scale via alpha.
    """
    if kind == "ridge":
        return Ridge(alpha=alpha, random_state=C.RANDOM_SEED)
    if kind == "xgb":
        import xgboost as xgb
        return xgb.XGBRegressor(
            n_estimators=400, max_depth=3, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.6,
            reg_alpha=0.5, reg_lambda=3.0,
            random_state=C.RANDOM_SEED, n_jobs=-1, verbosity=0,
        )
    raise ValueError(kind)


class DifficultyPredictor:
    """Embedder + head. Serializable. Response-free at inference."""

    def __init__(self, head=None, embedder_name: str = C.EMBEDDER):
        self.head = head if head is not None else make_head("ridge")
        self.embedder_name = embedder_name
        self._st = None

    # ── training on precomputed embeddings ──
    def fit(self, X_emb: np.ndarray, y: np.ndarray):
        self.head.fit(X_emb, y)
        return self

    def predict_emb(self, X_emb: np.ndarray) -> np.ndarray:
        return self.head.predict(X_emb)

    # ── inference from raw text (loads embedder lazily) ──
    def _encoder(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(self.embedder_name, device="cpu")
        return self._st

    def predict_text(self, texts) -> np.ndarray:
        emb = self._encoder().encode(list(texts), normalize_embeddings=True)
        return self.head.predict(np.asarray(emb, dtype=np.float32))

    # ── persistence ──
    def save(self, path: Path):
        joblib.dump({"head": self.head, "embedder_name": self.embedder_name}, path)

    @classmethod
    def load(cls, path: Path):
        d = joblib.load(path)
        obj = cls(head=d["head"], embedder_name=d["embedder_name"])
        return obj
