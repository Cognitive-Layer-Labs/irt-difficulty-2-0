"""
Stage 3 — embed (question + answer) with a frozen sentence encoder.

Response-free: only text in. Caches embeddings per model to data/processed/.

Run:
    PYTHONPATH=src .../python3 -m irt_difficulty.data.build_features [--model BAAI/bge-large-en-v1.5]
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from irt_difficulty import config as C


def _log(m): print(m, flush=True)


def embed(texts, model_name=C.EMBEDDER, batch=C.EMBED_BATCH) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    _log(f"  loading {model_name} …")
    st = SentenceTransformer(model_name, device="cpu")
    _log(f"  encoding {len(texts)} texts …")
    t0 = time.time()
    emb = st.encode(list(texts), batch_size=batch, normalize_embeddings=True,
                    show_progress_bar=True)
    _log(f"  done in {(time.time()-t0):.1f}s → shape {emb.shape}")
    return np.asarray(emb, dtype=np.float32)


def cache_path(model_name: str) -> Path:
    tag = model_name.split("/")[-1]
    return C.DATA_PROCESSED / f"embeddings_{tag}.npy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.EMBEDDER)
    args = ap.parse_args()

    _log(f"Stage 3 — embeddings ({args.model})")
    df = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet")
    emb = embed(df["input_text"].tolist(), args.model)

    out = cache_path(args.model)
    np.save(out, emb)
    _log(f"  saved → {out}  ({emb.shape})")
    # sanity: ids align with labels row order
    np.save(C.DATA_PROCESSED / "labels_qids.npy", df["qid"].to_numpy())
    _log("✓ Stage 3 done.")


if __name__ == "__main__":
    main()
