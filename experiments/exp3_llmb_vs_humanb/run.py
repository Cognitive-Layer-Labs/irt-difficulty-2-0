"""
exp3 — human-calibrated b  vs  LLM-population-calibrated b.

The thesis's direct, data-backed answer to "is difficulty just an LLM artifact?".
Same 782 Protobowl items; b_human from 35 human teams, b_llm_pop from 93 AI agents.
If they were the same construct, points would lie on the identity line.

Run:
    PYTHONPATH=src .../python3 experiments/exp3_llmb_vs_humanb/run.py
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from irt_difficulty import config as C
from irt_difficulty import viz


def main():
    df = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet").dropna(subset=["b_llm_pop"])
    bh, bl = df["b_human"].to_numpy(), df["b_llm_pop"].to_numpy()

    r  = pearsonr(bh, bl)[0]
    rho = spearmanr(bh, bl)[0]
    print(f"exp3 — human-b vs llm-b on {len(df)} items")
    print(f"  Pearson r   = {r:+.3f}")
    print(f"  Spearman ρ  = {rho:+.3f}")
    print(f"  mean human acc = {df['human_p'].mean():.3f} | mean AI acc = {df['ai_p'].mean():.3f}")
    print(f"  mean b_human   = {bh.mean():+.2f} | mean b_llm_pop = {bl.mean():+.2f}")

    # disagreement: hard-for-humans / easy-for-LLMs and vice-versa (z-scored)
    zh = (bh - bh.mean()) / bh.std()
    zl = (bl - bl.mean()) / bl.std()
    df = df.assign(gap=zh - zl)
    print("\n  Hardest for HUMANS relative to LLMs (humans struggle, LLMs don't):")
    for _, row in df.nlargest(5, "gap").iterrows():
        print(f"    [{row['category']:11s}] ha={row['human_p']:.2f} aia={row['ai_p']:.2f}  {row['answer_clean'][:42]}")
    print("\n  Hardest for LLMs relative to HUMANS:")
    for _, row in df.nsmallest(5, "gap").iterrows():
        print(f"    [{row['category']:11s}] ha={row['human_p']:.2f} aia={row['ai_p']:.2f}  {row['answer_clean'][:42]}")

    # ── plot (white background) ──
    viz.set_white_style()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    cats = sorted(df["category"].unique())
    cmap = plt.cm.tab10(np.linspace(0, 1, len(cats)))
    for c, color in zip(cats, cmap):
        s = df[df["category"] == c]
        axes[0].scatter(s["b_llm_pop"], s["b_human"], s=22, alpha=0.7,
                        color=color, label=c, edgecolors="none")
    lim = [min(bl.min(), bh.min()) - 0.3, max(bl.max(), bh.max()) + 0.3]
    axes[0].plot(lim, lim, ls="--", color=viz.PALETTE["neutral"], lw=1.5, label="identity")
    axes[0].set_xlim(lim); axes[0].set_ylim(lim)
    axes[0].set_xlabel("LLM-population difficulty  b_llm")
    axes[0].set_ylabel("human difficulty  b_human")
    axes[0].set_title(f"Human vs LLM difficulty\nr={r:.2f}, ρ={rho:.2f} — different constructs")
    axes[0].legend(fontsize=8, ncol=2, loc="upper left")

    axes[1].hist(df["gap"], bins=35, color=viz.PALETTE["blend"], alpha=0.85, edgecolor="white")
    axes[1].axvline(0, color=viz.PALETTE["neutral"], ls="--", lw=1.5)
    axes[1].set_xlabel("relative difficulty gap  z(b_human) − z(b_llm)")
    axes[1].set_ylabel("number of questions")
    axes[1].set_title("Where humans and LLMs disagree")
    fig.tight_layout()
    viz.save(fig, C.PLOTS_DIR / "exp3_human_vs_llm_difficulty.png")


if __name__ == "__main__":
    main()
