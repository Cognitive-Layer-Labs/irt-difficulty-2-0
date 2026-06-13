"""
Stage 2 — build human-calibrated difficulty labels (1PL b) and verify the spread.

For each question:
    human_p = mean human score   (over all human responses to the question's clues)
    b_human = -logit(clip(human_p))          higher b ⇒ harder
    b_llm_pop = -logit(clip(ai_p))           same, from ~93 AI agents (for exp3 only)

GO/NO-GO: b_human must have REAL spread (v1 collapsed to std≈0.05). We print the stats and
save a white-background histogram.

Run:
    PYTHONPATH=src .../python3 -m irt_difficulty.data.build_labels
"""
from __future__ import annotations
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from irt_difficulty import config as C
from irt_difficulty import viz


def _log(m): print(m, flush=True)

_BRACE = re.compile(r"[{}\[\]]")
def clean_answer(a: str) -> str:
    """'{First} Battle of {Bull Run} [or ...]' -> 'First Battle of Bull Run'."""
    if not isinstance(a, str):
        return ""
    a = re.split(r"\[or|\bprompt\b", a)[0]      # drop alternate-answer tail
    return _BRACE.sub("", a).strip()


def neg_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, C.EPSILON, 1 - C.EPSILON)
    return np.log((1 - p) / p)                  # = -logit(p); higher ⇒ harder


def _accuracy_per_question(resp: pd.DataFrame, qc2qid: dict) -> pd.DataFrame:
    r = resp.copy()
    r["qid"] = r["qc_id"].map(qc2qid)
    r = r.dropna(subset=["qid"])
    g = r.groupby("qid")["score"].agg(p="mean", n="count").reset_index()
    return g


def main():
    _log("Stage 2 — building human difficulty labels")

    questions = pd.read_parquet(C.DATA_RAW / "questions.parquet")
    clues     = pd.read_parquet(C.DATA_RAW / "clues.parquet")
    human     = pd.read_parquet(C.DATA_RAW / "responses_human.parquet")
    ai        = pd.read_parquet(C.DATA_RAW / "responses_ai.parquet")

    qc2qid = dict(zip(clues["qc_id"], clues["orig_qid"]))

    h = _accuracy_per_question(human, qc2qid).rename(columns={"p": "human_p", "n": "n_human"})
    a = _accuracy_per_question(ai,    qc2qid).rename(columns={"p": "ai_p",    "n": "n_ai"})

    df = (questions
          .merge(h, on="qid", how="inner")
          .merge(a, on="qid", how="left"))

    # quality filter
    before = len(df)
    df = df[df["n_human"] >= C.MIN_HUMAN_RESP].copy()
    _log(f"  kept {len(df)}/{before} questions with ≥{C.MIN_HUMAN_RESP} human responses")

    # targets
    df["b_human"]   = neg_logit(df["human_p"].to_numpy())
    df["b_llm_pop"] = neg_logit(df["ai_p"].to_numpy())

    # model input text
    df["answer_clean"] = df["answer_primary"].map(clean_answer)
    df["input_text"]   = df["question"].str.strip() + "\n\nAnswer: " + df["answer_clean"]

    out_cols = ["qid", "category", "subcategory", "difficulty", "question",
                "answer_primary", "answer_clean", "input_text",
                "human_p", "n_human", "b_human", "ai_p", "n_ai", "b_llm_pop"]
    df = df[[c for c in out_cols if c in df.columns]]
    df.to_parquet(C.DATA_PROCESSED / "labels.parquet", index=False)
    _log(f"  saved → {C.DATA_PROCESSED/'labels.parquet'}  ({len(df)} rows)")

    # ── GO/NO-GO: distribution of b_human ──
    b = df["b_human"].to_numpy()
    _log("\n══ b_human distribution (the go/no-go vs v1) ══")
    _log(f"  mean   = {b.mean():+.3f}")
    _log(f"  std    = {b.std():.3f}      (v1 was 0.055 — collapsed)")
    _log(f"  range  = [{b.min():+.3f}, {b.max():+.3f}]   (v1 was [-0.21, +0.21])")
    for q in (1, 5, 25, 50, 75, 95, 99):
        _log(f"    p{q:<2d} = {np.percentile(b, q):+.3f}")
    frac_center = np.mean((b > -0.1) & (b < 0.1))
    _log(f"  fraction in (-0.1,+0.1) = {frac_center:.1%}   (v1 was 93.1%)")

    # per-domain mean difficulty (sanity)
    _log("\n  mean b_human by category:")
    for cat, sub in df.groupby("category"):
        _log(f"    {cat:16s} n={len(sub):4d}  mean_b={sub['b_human'].mean():+.2f}  "
             f"human_acc={sub['human_p'].mean():.2f}")

    # ── histogram (white background) ──
    viz.set_white_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(b, bins=40, color=viz.PALETTE["human"], alpha=0.85, edgecolor="white")
    ax.axvline(b.mean(), color=viz.PALETTE["llm"], ls="--", lw=2,
               label=f"mean={b.mean():.2f}")
    ax.set_xlabel("human-calibrated difficulty  b  =  −logit(human accuracy)")
    ax.set_ylabel("number of questions")
    ax.set_title(f"v2 human difficulty has real spread (std={b.std():.2f})\n"
                 f"vs v1 LLM-calibrated collapse (std=0.05)")
    ax.legend()
    viz.save(fig, C.PLOTS_DIR / "stage2_b_human_distribution.png")

    _log("\n✓ Stage 2 done.")


if __name__ == "__main__":
    main()
