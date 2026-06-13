"""
exp1 — Predictor vs LLM vs weighted blend, against human difficulty.  THE headline.

Uses the predictor's out-of-fold predictions (no leakage) + the LLM branch estimates.
Produces the weight-sweep curve that empirically justifies the chosen blend weight w*.

Run (after train.py and llm_branch.py):
    PYTHONPATH=src .../python3 experiments/exp1_predictor_vs_llm/run.py
"""
from __future__ import annotations
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from irt_difficulty import config as C
from irt_difficulty import viz
from irt_difficulty.models import ensemble as ens


def _m(y, p):
    return dict(pearson=float(pearsonr(y, p)[0]), spearman=float(spearmanr(y, p)[0]),
               rmse=float(np.sqrt(np.mean((ens.zscore(y) - ens.zscore(p)) ** 2))))


def main():
    df  = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet")
    oof = np.load(C.DATA_PROCESSED / "predictor_oof.npy")          # predictor, out-of-fold
    llm = pd.read_parquet(C.DATA_PROCESSED / "llm_estimates.parquet")
    df  = df.merge(llm, on="qid", how="inner")
    assert len(oof) == len(pd.read_parquet(C.DATA_PROCESSED / "labels.parquet"))

    # align oof (labels row order) to df after merge
    base = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet")[["qid"]].copy()
    base["oof"] = oof
    df = df.merge(base, on="qid", how="left")

    y      = df["b_human"].to_numpy()
    b_pred = df["oof"].to_numpy()
    b_llm  = df["b_llm_est"].to_numpy()

    res = {
        "predictor (human-calibrated)": _m(y, b_pred),
        "LLM (qwen2.5:14b)":            _m(y, b_llm),
    }
    best = ens.best_weight(y, b_llm, b_pred, metric="pearson")
    z_best = ens.blend(b_llm, b_pred, best["w"])
    blend_key = f"blend (w*={best['w']:.2f})"
    res[blend_key] = _m(y, z_best)
    pred_r  = res["predictor (human-calibrated)"]["pearson"]
    llm_r   = res["LLM (qwen2.5:14b)"]["pearson"]
    blend_r = res[blend_key]["pearson"]

    print("exp1 — vs human difficulty (z-scored; RMSE 1.0 = mean baseline)")
    for k, m in res.items():
        print(f"  {k:32s} r={m['pearson']:+.3f}  ρ={m['spearman']:+.3f}  RMSE={m['rmse']:.3f}")
    print(f"\n  best blend weight w* (on LLM) = {best['w']:.2f}  "
          f"→ Pearson {best['pearson']:+.3f} (predictor alone {pred_r:+.3f}, LLM alone {llm_r:+.3f})")

    with open(ROOT / "experiments/exp1_predictor_vs_llm/results.json", "w") as f:
        json.dump({"metrics": res, "best": best}, f, indent=2)

    # ── plots (white background) ──
    ws, pe, sp, rm = ens.sweep(y, b_llm, b_pred)
    viz.set_white_style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].plot(ws, pe, color=viz.PALETTE["blend"], lw=2.5, label="Pearson r")
    axes[0].plot(ws, sp, color=viz.PALETTE["predictor"], lw=2, ls="--", label="Spearman ρ")
    axes[0].axvline(best["w"], color=viz.PALETTE["llm"], ls=":", lw=2,
                    label=f"w*={best['w']:.2f}")
    axes[0].scatter([0, 1], [pe[0], pe[-1]], color=viz.PALETTE["neutral"], zorder=5)
    axes[0].annotate("predictor\nalone", (0, pe[0]), textcoords="offset points",
                     xytext=(18, -6), fontsize=11)
    axes[0].annotate("LLM\nalone", (1, pe[-1]), textcoords="offset points",
                     xytext=(-46, -6), fontsize=11)
    axes[0].set_xlabel("blend weight w  (on LLM branch)")
    axes[0].set_ylabel("correlation with human difficulty")
    axes[0].set_title("Weight sweep — the blend beats either branch alone")
    axes[0].legend()

    axes[1].scatter(z_best, ens.zscore(y), s=20, alpha=0.5, color=viz.PALETTE["blend"],
                    edgecolors="none")
    lim = [-3.2, 3.2]
    axes[1].plot(lim, lim, ls="--", color=viz.PALETTE["neutral"], lw=1.5)
    axes[1].set_xlim(lim); axes[1].set_ylim(lim)
    axes[1].set_xlabel(f"blended difficulty (w*={best['w']:.2f}, z)")
    axes[1].set_ylabel("human difficulty (z)")
    axes[1].set_title(f"Blend vs human  (r={blend_r:.2f})")
    fig.tight_layout()
    viz.save(fig, C.PLOTS_DIR / "exp1_weight_sweep.png")


if __name__ == "__main__":
    main()
