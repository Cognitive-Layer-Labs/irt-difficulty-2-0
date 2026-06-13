"""
Weighted ensemble of the (human-calibrated) predictor and the LLM branch.

    b_final = w · b_llm + (1 − w) · b_predictor

Estimates are z-scored first so the weight is meaningful and the blend is on a common scale
(correlation is scale-invariant; RMSE is then in standard-deviation units, 1.0 = mean baseline).
"""
from __future__ import annotations
import numpy as np
from scipy.stats import pearsonr, spearmanr


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-12)


def blend(b_llm, b_pred, w: float) -> np.ndarray:
    return w * zscore(b_llm) + (1.0 - w) * zscore(b_pred)


def sweep(b_human, b_llm, b_pred, n=101):
    """Return (ws, pearson[w], spearman[w], rmse[w]) over w in [0,1]."""
    zh = zscore(b_human)
    ws = np.linspace(0, 1, n)
    pe, sp, rm = [], [], []
    for w in ws:
        z = w * zscore(b_llm) + (1 - w) * zscore(b_pred)
        pe.append(pearsonr(zh, z)[0])
        sp.append(spearmanr(zh, z)[0])
        rm.append(float(np.sqrt(np.mean((zh - z) ** 2))))
    return ws, np.array(pe), np.array(sp), np.array(rm)


def best_weight(b_human, b_llm, b_pred, metric="pearson"):
    ws, pe, sp, rm = sweep(b_human, b_llm, b_pred)
    score = {"pearson": pe, "spearman": sp}[metric]
    i = int(np.argmax(score))
    return {"w": float(ws[i]), "pearson": float(pe[i]), "spearman": float(sp[i]),
            "rmse": float(rm[i])}
