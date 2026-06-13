# irt-difficulty-2-0

**A semantic, response-free item-difficulty predictor calibrated on real human test-takers.**

Part of the thesis *"Evaluarea cunoașterii prin inteligență artificială și certificarea
rezultatelor pe blockchain într-un ecosistem Knowledge as Liquidity — Protocolul Proof of
Cognitive Work."* This module is a **component** of the PoCW protocol: it scores how difficult
a question is, so cognitive work can be weighted.

---

## Why v2 (what was wrong with v1)

The previous module (`PoCW-IRT-Calibrator`, now **archived**) calibrated IRT difficulty on the
answers of **12 small LLMs**. Two fatal problems:

1. **Circularity / defensibility** — "difficulty for an LLM population" is not human difficulty;
   a reviewer rightly objects that IRT calibrated on LLMs measures the wrong thing.
2. **b-compression** — the 12 models had near-identical ability (θ≈0), so the fitted difficulty
   `b` collapsed to `std≈0.05`, range `[-0.22, +0.22]`. The regressor correctly learned to predict
   ≈0 for everything → `a≈1, b≈0` for any question. Useless.

See `../PoCW-IRT-Calibrator/ARCHIVED.md` for the full post-mortem.

## What v2 does differently

| | v1 (archived) | v2 (this repo) |
|---|---|---|
| Difficulty calibrated on | 12 small LLMs | **real humans** (Protobowl players) |
| IRT model | 2PL (a, b) — `a` degenerate | **1PL** — predict only `b` |
| Difficulty spread | collapsed (std 0.05) | real human spread |
| Model at inference | semantic, response-free | semantic, **response-free** |
| LLM role | *was* the ground truth | a **separate, weighted** branch |
| Defensibility | "calibrated on LLMs" ✗ | "calibrated on humans, LLM is one weighted signal" ✓ |

## Architecture

```
text(question + answer) ─► [PREDICTOR]  embeddings(frozen) → b   (trained on HUMAN difficulty)
text(question + answer) ─► [LLM branch] local ~14B estimates b

   D_final = w · b_LLM + (1 − w) · b_predictor      # w tunable; chosen empirically
```

The **predictor branch is LLM-free** on purpose — that keeps the human-vs-LLM ensemble honest and
is the answer to "is this just an LLM?".

## Data

- **Difficulty labels**: human players in [`mgor/protobowl-11-13-agent-responses`](https://huggingface.co/datasets/mgor/protobowl-11-13-agent-responses)
  → per question `b = logit(human accuracy)`. Broad domains (history, science, literature, fine
  arts, philosophy…). Calibrated on the CAIMIRA dataset (EMNLP 2024).
- **Questions**: [`mgor/protobowl-11-13`](https://huggingface.co/datasets/mgor/protobowl-11-13).
- **Free bonus**: the same dataset has ~70 AI agents answering the same items → lets us compute
  **LLM-calibrated b** and compare it to **human-calibrated b** at zero extra cost.

## Layout

```
src/irt_difficulty/   # library: data → labels → features → model → ensemble
serving/              # drop-in sidecar for PoCW (same /predict contract)
experiments/          # exp1 predictor-vs-LLM, exp2 cross-dataset, exp3 llm-b vs human-b
docs/DESIGN.md        # full design & methodology
```

## Status

🚧 Under construction. See `docs/DESIGN.md`.
