"""
Stage 4 — cross-validate the predictor and fit the final model.

GATE: is human b predictable from text ABOVE the mean baseline?
Reports Pearson/Spearman/RMSE/MAE vs two baselines (mean, question-length heuristic),
for Ridge (alpha grid) and XGBoost; picks the best by CV Spearman; fits & saves it.

Run:
    PYTHONPATH=src .../python3 -m irt_difficulty.train [--emb embeddings_bge-small-en-v1.5.npy]
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error

from irt_difficulty import config as C
from irt_difficulty.models.predictor import DifficultyPredictor, make_head
from irt_difficulty.data.build_features import cache_path


def _log(m): print(m, flush=True)


def cv_oof(make_model, X, y, n_splits=5):
    """Return out-of-fold predictions."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=C.RANDOM_SEED)
    oof = np.zeros(len(y))
    for tr, va in kf.split(X):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    return oof


def metrics(y, pred) -> dict:
    return {
        "pearson":  float(pearsonr(y, pred)[0]),
        "spearman": float(spearmanr(y, pred)[0]),
        "rmse":     float(np.sqrt(mean_squared_error(y, pred))),
        "mae":      float(mean_absolute_error(y, pred)),
    }


def _row(name, m):
    return (f"  {name:26s} r={m['pearson']:+.3f}  ρ={m['spearman']:+.3f}  "
            f"RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=cache_path(C.EMBEDDER).name,
                    help="embeddings file in data/processed/")
    args = ap.parse_args()

    df = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet")
    X = np.load(C.DATA_PROCESSED / args.emb).astype(np.float64)  # float64: stable Ridge solve
    y = df["b_human"].to_numpy().astype(np.float64)
    assert len(X) == len(y), f"emb {len(X)} vs labels {len(y)}"
    _log(f"Stage 4 — CV on {len(y)} items, embeddings {X.shape} ({args.emb})\n")

    results = {}

    # ── baselines ──
    mean_pred = np.full_like(y, y.mean())
    results["baseline: mean"] = metrics(y, mean_pred)
    qlen = df["question"].str.len().to_numpy().astype(float).reshape(-1, 1)
    qlen_oof = cv_oof(lambda: make_head("ridge", alpha=1.0),
                      (qlen - qlen.mean()) / qlen.std(), y)
    results["baseline: q-length"] = metrics(y, qlen_oof)

    # ── Ridge alpha grid ──
    best = (None, -1)  # (key, spearman)
    for alpha in (1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
        oof = cv_oof(lambda a=alpha: make_head("ridge", alpha=a), X, y)
        m = metrics(y, oof)
        results[f"ridge(α={alpha:g})"] = m
        if m["spearman"] > best[1]:
            best = (("ridge", {"alpha": alpha}), m["spearman"])

    # ── XGBoost ──
    oof = cv_oof(lambda: make_head("xgb"), X, y)
    m = metrics(y, oof)
    results["xgboost"] = m
    if m["spearman"] > best[1]:
        best = (("xgb", {}), m["spearman"])

    # ── report ──
    _log("══ 5-fold CV (out-of-fold) ══")
    for name, mm in results.items():
        _log(_row(name, mm))

    (kind, kw), _ = best
    _log(f"\n  ▶ best: {kind} {kw}  (CV ρ={best[1]:.3f})")

    # ── fit final on all data & save ──
    head = make_head(kind, **kw)
    head.fit(X, y)
    pred = DifficultyPredictor(head=head, embedder_name=C.EMBEDDER)
    out = C.MODELS_DIR / "difficulty_predictor.joblib"
    pred.save(out)
    _log(f"  saved final model → {out}")

    # persist metrics + oof for downstream experiments
    import json
    with open(C.MODELS_DIR / "cv_metrics.json", "w") as f:
        json.dump({"results": results, "best": {"kind": kind, "kw": kw,
                   "cv_spearman": best[1]}, "emb": args.emb}, f, indent=2)
    best_oof = cv_oof(lambda: make_head(kind, **kw), X, y)
    np.save(C.DATA_PROCESSED / "predictor_oof.npy", best_oof)
    _log("✓ Stage 4 done.")


if __name__ == "__main__":
    main()
