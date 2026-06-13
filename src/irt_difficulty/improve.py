"""
Improve the 1PL predictor — systematic CV sweep over input variants, features, embedders, heads.

Quizbowl difficulty is driven largely by ANSWER OBSCURITY, so we test adding the answer's
Wikipedia summary (page_summary, already in the dataset) and metadata features.

Picks the best config by CV Spearman, retrains, overwrites the saved model + OOF.

Run:
    PYTHONPATH=src .../python3 -m irt_difficulty.improve [--embedders bge-small,bge-large]
"""
from __future__ import annotations
import argparse, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from datasets import load_dataset

from irt_difficulty import config as C
from irt_difficulty.models.predictor import make_head, DifficultyPredictor
from irt_difficulty.train import cv_oof, metrics, _row

EMB = {"bge-small": "BAAI/bge-small-en-v1.5", "bge-large": "BAAI/bge-large-en-v1.5"}


def _log(m): print(m, flush=True)


def enrich_labels() -> pd.DataFrame:
    """Add page_summary (answer obscurity) + n_clues + metadata to labels."""
    df = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet")
    # page_summary from the questions config
    q = load_dataset(C.HF_QUESTIONS_DS, C.HF_QUESTIONS_CFG, split="eval").to_pandas()
    q = q[["qid", "page_summary"]]
    df = df.merge(q, on="qid", how="left")
    df["page_summary"] = df["page_summary"].fillna("")
    # n_clues from clues
    clues = pd.read_parquet(C.DATA_RAW / "clues.parquet")
    nclue = clues.groupby("orig_qid").size().rename("n_clues")
    df = df.merge(nclue, left_on="qid", right_index=True, how="left")
    df["n_clues"] = df["n_clues"].fillna(1)
    return df


def build_inputs(df) -> dict[str, list[str]]:
    qa  = (df["question"].str.strip() + "\n\nAnswer: " + df["answer_clean"]).tolist()
    # q + answer + wiki summary of the answer (obscurity signal)
    qas = (df["question"].str.strip() + "\n\nAnswer: " + df["answer_clean"]
           + "\n\nAbout the answer: " + df["page_summary"].str.slice(0, 600)).tolist()
    return {"qa": qa, "qas": qas}


def metadata_features(df) -> np.ndarray:
    cats = pd.get_dummies(df["category"], prefix="cat").to_numpy(dtype=float)
    num = np.column_stack([
        df["question"].str.len().to_numpy(float),
        df["answer_clean"].str.len().to_numpy(float),
        df["page_summary"].str.len().to_numpy(float),
        df["n_clues"].to_numpy(float),
    ])
    num = (num - num.mean(0)) / (num.std(0) + 1e-9)
    return np.hstack([cats, num])


def embed(texts, model_key, tag) -> np.ndarray:
    cache = C.DATA_PROCESSED / f"emb_{model_key}_{tag}.npy"
    if cache.exists():
        return np.load(cache).astype(np.float64)
    from sentence_transformers import SentenceTransformer
    _log(f"  embedding {tag} with {model_key} …")
    st = SentenceTransformer(EMB[model_key], device="cpu")
    e = st.encode(list(texts), batch_size=C.EMBED_BATCH, normalize_embeddings=True,
                  show_progress_bar=False).astype(np.float64)
    np.save(cache, e)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedders", default="bge-small")  # comma list; add bge-large to compare
    args = ap.parse_args()
    embedders = args.embedders.split(",")

    df = enrich_labels()
    y = df["b_human"].to_numpy(float)
    inputs = build_inputs(df)
    feats = metadata_features(df)
    _log(f"Improve sweep on {len(df)} items | feats {feats.shape}\n")

    heads = {"ridge3": ("ridge", {"alpha": 3.0}), "ridge10": ("ridge", {"alpha": 10.0}),
             "ridge30": ("ridge", {"alpha": 30.0}), "xgb": ("xgb", {})}

    results = {}
    best = (None, -1)  # (config, spearman)

    for ek in embedders:
        for inp_name, texts in inputs.items():
            E = embed(texts, ek, inp_name)
            variants = {f"{ek}:{inp_name}": E,
                        f"{ek}:{inp_name}+feat": np.hstack([E, feats])}
            for vname, X in variants.items():
                for hname, (kind, kw) in heads.items():
                    oof = cv_oof(lambda k=kind, w=kw: make_head(k, **w), X, y)
                    m = metrics(y, oof)
                    key = f"{vname}|{hname}"
                    results[key] = m
                    if m["spearman"] > best[1]:
                        best = ((ek, inp_name, vname, X, kind, kw), m["spearman"])

    # feature-only baseline
    oof = cv_oof(lambda: make_head("ridge", alpha=10.0), feats, y)
    results["feat-only|ridge10"] = metrics(y, oof)

    _log("══ CV sweep (5-fold OOF), sorted by Spearman ══")
    for k, m in sorted(results.items(), key=lambda kv: -kv[1]["spearman"]):
        _log(_row(k, m))

    (ek, inp_name, vname, X, kind, kw), sp = best
    _log(f"\n  ▶ BEST: {vname} | {kind}{kw}  (CV ρ={sp:.3f})   "
         f"[was bge-small:qa ρ≈0.195]")

    # retrain best & save (overwrite)
    head = make_head(kind, **kw)
    head.fit(X, y)
    # store which input variant the winner uses, so serving can reproduce it
    pred = DifficultyPredictor(head=head, embedder_name=EMB[ek])
    pred.save(C.MODELS_DIR / "difficulty_predictor.joblib")
    np.save(C.DATA_PROCESSED / "predictor_oof.npy",
            cv_oof(lambda: make_head(kind, **kw), X, y))
    with open(C.MODELS_DIR / "improve_results.json", "w") as f:
        json.dump({"results": results,
                   "best": {"embedder": ek, "input": inp_name, "variant": vname,
                            "head": kind, "kw": kw, "cv_spearman": sp}}, f, indent=2)
    _log(f"  saved improved model (input='{inp_name}', uses_features={'+feat' in vname})")


if __name__ == "__main__":
    main()
