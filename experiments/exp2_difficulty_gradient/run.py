"""
exp2a — difficulty gradient: questions sorted by ground-truth human difficulty, with the
model's prediction and qwen2.5:14b's estimate overlaid.

x = question rank (1..N, sorted easy→hard by human b)
y = difficulty b (calibrated to the human scale)

Shows visually how well the trained predictor and the LLM track the real difficulty gradient.

Run:
    PYTHONPATH=src .../python3 experiments/exp2_difficulty_gradient/run.py
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from irt_difficulty import config as C
from irt_difficulty import viz


def calibrate(pred, target):
    """Linear-map pred onto target's scale (monotonic; keeps correlation, aligns axis)."""
    a, b = np.polyfit(pred, target, 1)
    return a * pred + b


def rolling(x, w=41):
    s = pd.Series(x)
    return s.rolling(w, center=True, min_periods=max(5, w // 3)).mean().to_numpy()


def main():
    labels = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet")
    oof    = np.load(C.DATA_PROCESSED / "predictor_oof.npy")
    llm    = pd.read_parquet(C.DATA_PROCESSED / "llm_estimates.parquet")
    df = labels.assign(b_pred=oof).merge(llm[["qid", "b_llm_est"]], on="qid", how="left")

    y = df["b_human"].to_numpy()
    df["b_pred_cal"] = calibrate(df["b_pred"].to_numpy(), y)
    df["b_llm_cal"]  = calibrate(df["b_llm_est"].to_numpy(), y)

    r_pred = pearsonr(y, df["b_pred"])[0]
    r_llm  = pearsonr(y, df["b_llm_est"])[0]

    df = df.sort_values("b_human").reset_index(drop=True)
    x = np.arange(1, len(df) + 1)

    viz.set_white_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 6.5))

    ax.scatter(x, df["b_pred_cal"], s=10, alpha=0.18, color=viz.PALETTE["predictor"])
    ax.scatter(x, df["b_llm_cal"],  s=10, alpha=0.18, color=viz.PALETTE["llm"])
    ax.plot(x, df["b_human"], color=viz.PALETTE["human"], lw=2.8,
            label="ground truth (human b)", zorder=5)
    ax.plot(x, rolling(df["b_pred_cal"]), color=viz.PALETTE["predictor"], lw=2.4,
            label=f"predictor  (r={r_pred:.2f})")
    ax.plot(x, rolling(df["b_llm_cal"]), color=viz.PALETTE["llm"], lw=2.4, ls="--",
            label=f"qwen2.5:14b  (r={r_llm:.2f})")

    ax.set_xlabel("question rank (sorted easy → hard by ground-truth human difficulty)")
    ax.set_ylabel("difficulty  b  (calibrated to human scale)")
    ax.set_title("Tracking the human difficulty gradient: predictor vs qwen2.5:14b\n"
                 "(rolling mean over 41 questions; both calibrated to human b)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    viz.save(fig, C.PLOTS_DIR / "exp2_difficulty_gradient.png")

    # numeric summary across difficulty terciles
    df["tercile"] = pd.qcut(df["b_human"], 3, labels=["easy", "medium", "hard"])
    print("exp2a — gradient tracking (mean calibrated b per tercile):")
    print(f"  {'tercile':8s} {'human':>8s} {'predictor':>10s} {'qwen14b':>10s}")
    for t, s in df.groupby("tercile", observed=True):
        print(f"  {t:8s} {s['b_human'].mean():+8.2f} {s['b_pred_cal'].mean():+10.2f} "
              f"{s['b_llm_cal'].mean():+10.2f}")


if __name__ == "__main__":
    main()
