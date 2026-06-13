"""
exp2b — cross-dataset transfer to ARC (the #1 risk: quizbowl → general questions).

Trains a TRANSFERABLE model (question + answer only, bge-large — no quizbowl-specific
page_summary/metadata) on the human difficulty, then applies it to ARC-Easy vs ARC-Challenge.
ARC's Easy/Challenge split is human-defined difficulty → weak external validation:
if transfer works, predicted b(Challenge) > b(Easy).

Run:
    PYTHONPATH=src .../python3 experiments/exp2_cross_dataset/run.py
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from datasets import load_dataset

from irt_difficulty import config as C
from irt_difficulty import viz
from irt_difficulty.models.predictor import make_head


def arc_texts(split_cfg):
    ds = load_dataset("allenai/ai2_arc", split_cfg, split="test")
    out = []
    for r in ds:
        labels = r["choices"]["label"]; texts = r["choices"]["text"]
        ans = dict(zip(labels, texts)).get(r["answerKey"], "")
        out.append(f"{r['question'].strip()}\n\nAnswer: {ans.strip()}")
    return out


def main():
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(C.EMB if hasattr(C, "EMB") else "BAAI/bge-large-en-v1.5", device="cpu")

    # transferable model: quizbowl bge-large:qa embeddings (cached) → b_human
    labels = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet")
    Xq = np.load(C.DATA_PROCESSED / "emb_bge-large_qa.npy").astype(np.float64)
    y  = labels["b_human"].to_numpy(float)
    head = make_head("ridge", alpha=3.0).fit(Xq, y)
    print(f"transferable model trained on {len(y)} quizbowl items (bge-large:qa)")

    rows = []
    for cfg, name in [("ARC-Easy", "easy"), ("ARC-Challenge", "challenge")]:
        texts = arc_texts(cfg)
        emb = st.encode(texts, batch_size=64, normalize_embeddings=True,
                        show_progress_bar=False).astype(np.float64)
        bpred = head.predict(emb)
        for b in bpred:
            rows.append({"split": name, "b_pred": float(b)})
        print(f"  ARC-{name:9s} n={len(texts):4d}  mean b_pred={bpred.mean():+.3f}  std={bpred.std():.3f}")

    df = pd.DataFrame(rows)
    me = df[df.split == "easy"]["b_pred"]; mc = df[df.split == "challenge"]["b_pred"]
    delta = mc.mean() - me.mean()
    pooled = np.sqrt((me.var() + mc.var()) / 2)
    d = delta / pooled
    print(f"\n  Δ mean b_pred (challenge − easy) = {delta:+.3f}   (expected > 0)")
    print(f"  Cohen's d = {d:+.3f}")
    print("  → " + ("transfers: harder ARC split gets higher predicted difficulty"
                    if delta > 0 else "does NOT transfer cleanly (honest negative)"))

    viz.set_white_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bins = np.linspace(df.b_pred.min(), df.b_pred.max(), 40)
    ax.hist(me, bins=bins, alpha=0.6, color=viz.PALETTE["predictor"], label=f"ARC-Easy (μ={me.mean():.2f})")
    ax.hist(mc, bins=bins, alpha=0.6, color=viz.PALETTE["llm"], label=f"ARC-Challenge (μ={mc.mean():.2f})")
    ax.set_xlabel("predicted difficulty b (model trained on quizbowl, applied to ARC)")
    ax.set_ylabel("number of questions")
    ax.set_title(f"Cross-dataset transfer to ARC\nΔ={delta:+.2f}, Cohen's d={d:+.2f}")
    ax.legend()
    fig.tight_layout()
    viz.save(fig, C.PLOTS_DIR / "exp2_cross_dataset_arc.png")


if __name__ == "__main__":
    main()
