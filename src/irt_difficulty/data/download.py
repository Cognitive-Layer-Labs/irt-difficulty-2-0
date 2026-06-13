"""
Stage 1 — download Protobowl/CAIMIRA data from HuggingFace and verify the joins.

Pulls:
  • questions          (mgor/protobowl-11-13, config 'questions')
  • progressive-clues  (mgor/protobowl-11-13, config 'progressive-clues')
  • human responses    (mgor/protobowl-11-13-agent-responses, all '<n>-players_g<m>' configs)
  • ai responses       (the remaining ~70 agent configs)  — for exp3 only

Saves parquet files to data/raw/ and prints join-verification stats.

Run:
    PoCW-IRT-Calibrator/.venv/bin/python3 -m irt_difficulty.data.download
(from the repo's src/ on PYTHONPATH — see __main__ guard for a path shim)
"""
from __future__ import annotations
import sys, time
from pathlib import Path

# allow running as a script: add src/ to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from datasets import load_dataset, get_dataset_config_names

from irt_difficulty import config as C


def _log(m): print(m, flush=True)


def download_questions() -> pd.DataFrame:
    _log(f"\n── questions ({C.HF_QUESTIONS_DS}/{C.HF_QUESTIONS_CFG}) ──")
    ds = load_dataset(C.HF_QUESTIONS_DS, C.HF_QUESTIONS_CFG, split="eval")
    df = ds.to_pandas()
    keep = ["qid", "category", "subcategory", "question", "answer",
            "answer_primary", "difficulty", "question_set"]
    df = df[[c for c in keep if c in df.columns]].copy()
    _log(f"  {len(df)} questions | categories: {sorted(df['category'].unique())}")
    df.to_parquet(C.DATA_RAW / "questions.parquet", index=False)
    return df


def download_clues() -> pd.DataFrame:
    _log(f"\n── progressive-clues ({C.HF_QUESTIONS_DS}/{C.HF_CLUES_CFG}) ──")
    ds = load_dataset(C.HF_QUESTIONS_DS, C.HF_CLUES_CFG, split="eval")
    df = ds.to_pandas()
    # metadata is a struct; flatten the bits we need
    keep = ["qc_id", "orig_qid", "n_clues", "full_quiz_question"]
    df = df[[c for c in keep if c in df.columns]].copy()
    _log(f"  {len(df)} clue rows for {df['orig_qid'].nunique()} questions")
    df.to_parquet(C.DATA_RAW / "clues.parquet", index=False)
    return df


def download_responses() -> tuple[pd.DataFrame, pd.DataFrame]:
    _log(f"\n── agent responses ({C.HF_RESPONSES_DS}) ──")
    configs = get_dataset_config_names(C.HF_RESPONSES_DS)
    human_cfgs = [c for c in configs if C.is_human_config(c)]
    ai_cfgs    = [c for c in configs if not C.is_human_config(c)]
    _log(f"  {len(configs)} agents total → {len(human_cfgs)} human, {len(ai_cfgs)} AI")

    def _load_group(cfgs, tag):
        frames = []
        for i, cfg in enumerate(cfgs, 1):
            d = load_dataset(C.HF_RESPONSES_DS, cfg, split="train").to_pandas()
            d = d[["agent_type", "qc_id", "score"]].copy()
            d["agent_config"] = cfg
            frames.append(d)
            if i % 20 == 0 or i == len(cfgs):
                _log(f"    {tag}: {i}/{len(cfgs)} configs")
        return pd.concat(frames, ignore_index=True)

    human = _load_group(human_cfgs, "human")
    ai    = _load_group(ai_cfgs, "ai")
    _log(f"  human responses: {len(human):,} rows | ai responses: {len(ai):,} rows")
    human.to_parquet(C.DATA_RAW / "responses_human.parquet", index=False)
    ai.to_parquet(C.DATA_RAW / "responses_ai.parquet", index=False)
    return human, ai


def verify_joins(questions, clues, human):
    _log("\n── JOIN VERIFICATION ──")
    # qc_id -> orig_qid via clues
    clue_qids = set(clues["orig_qid"])
    q_qids    = set(questions["qid"])
    resp_qcids = set(human["qc_id"])
    clue_qcids = set(clues["qc_id"])

    matched_qc = resp_qcids & clue_qcids
    _log(f"  human response qc_ids:        {len(resp_qcids):,}")
    _log(f"  qc_ids joinable to a clue:    {len(matched_qc):,} "
         f"({100*len(matched_qc)/max(len(resp_qcids),1):.1f}%)")
    _log(f"  clue orig_qids ∩ question qids: {len(clue_qids & q_qids):,} / {len(q_qids):,} questions")

    # how many human responses per question (after mapping qc->qid)
    qc2qid = dict(zip(clues["qc_id"], clues["orig_qid"]))
    h = human.copy()
    h["qid"] = h["qc_id"].map(qc2qid)
    per_q = h.dropna(subset=["qid"]).groupby("qid").size()
    _log(f"  human responses / question: "
         f"min={per_q.min()}, median={int(per_q.median())}, max={per_q.max()}")
    enough = (per_q >= C.MIN_HUMAN_RESP).sum()
    _log(f"  questions with ≥{C.MIN_HUMAN_RESP} human responses: {enough} / {per_q.shape[0]}")


def main():
    t0 = time.time()
    _log("Stage 1 — downloading Protobowl/CAIMIRA data")
    questions = download_questions()
    clues     = download_clues()
    human, ai = download_responses()
    verify_joins(questions, clues, human)
    _log(f"\n✓ done in {(time.time()-t0)/60:.1f} min → {C.DATA_RAW}")


if __name__ == "__main__":
    main()
