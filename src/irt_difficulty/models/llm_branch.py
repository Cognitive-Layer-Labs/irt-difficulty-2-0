"""
LLM branch — a local ~14B model estimates difficulty, on the SAME scale as the human label.

We ask for p = estimated fraction of knowledgeable quiz players who answer correctly,
then b_llm = -logit(p)  (identical construction to b_human). Cached to data/processed/.

Run:
    PYTHONPATH=src .../python3 -m irt_difficulty.models.llm_branch
"""
from __future__ import annotations
import asyncio, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import aiohttp

from irt_difficulty import config as C

SYSTEM = (
    "You are a psychometrics expert estimating question difficulty for a population of "
    "skilled quiz-competition players. Given a trivia question and its answer, estimate the "
    "probability that a knowledgeable competitive quiz player answers it correctly. "
    "Account for how obscure the answer is and how hard the clues are. "
    'Respond ONLY with JSON: {"p_correct": <float between 0.01 and 0.99>}'
)


def neg_logit(p: float) -> float:
    p = min(max(p, C.EPSILON), 1 - C.EPSILON)
    return float(np.log((1 - p) / p))


async def _ask(session, sem, qid, text, retries=2):
    body = {"model": C.OLLAMA_MODEL, "stream": False, "format": "json",
            "options": {"temperature": 0.0},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": text[:4000]}]}
    async with sem:
        for attempt in range(retries + 1):
            try:
                async with session.post(f"{C.OLLAMA_URL}/api/chat", json=body,
                                        timeout=aiohttp.ClientTimeout(total=120)) as r:
                    d = await r.json()
                    p = float(json.loads(d["message"]["content"])["p_correct"])
                    return qid, p
            except Exception:
                if attempt == retries:
                    return qid, None
                await asyncio.sleep(1.0)


async def _run(df, concurrency=6):
    sem = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession() as session:
        tasks = [_ask(session, sem, row.qid, row.input_text) for row in df.itertuples()]
        out = {}
        done = 0
        for fut in asyncio.as_completed(tasks):
            qid, p = await fut
            out[qid] = p
            done += 1
            if done % 50 == 0:
                print(f"  LLM {done}/{len(tasks)}", flush=True)
        return out


def main():
    df = pd.read_parquet(C.DATA_PROCESSED / "labels.parquet")
    cache = C.DATA_PROCESSED / "llm_estimates.parquet"
    print(f"LLM branch — {C.OLLAMA_MODEL} on {len(df)} questions")
    t0 = time.time()
    out = asyncio.run(_run(df))
    res = pd.DataFrame({"qid": list(out.keys()),
                        "p_llm": [out[k] for k in out.keys()]})
    n_fail = res["p_llm"].isna().sum()
    res["p_llm"] = res["p_llm"].fillna(res["p_llm"].median())
    res["b_llm_est"] = res["p_llm"].map(neg_logit)
    res.to_parquet(cache, index=False)
    print(f"  done in {(time.time()-t0)/60:.1f} min | failures={n_fail} | saved → {cache}")
    print(f"  b_llm_est: mean={res['b_llm_est'].mean():+.2f} std={res['b_llm_est'].std():.2f} "
          f"range=[{res['b_llm_est'].min():+.2f},{res['b_llm_est'].max():+.2f}]")


if __name__ == "__main__":
    main()
