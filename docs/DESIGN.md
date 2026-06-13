# Design — irt-difficulty-2-0

A semantic, **response-free** predictor of **human-calibrated** item difficulty (1PL `b`),
ensembled with a local LLM, used as a difficulty oracle inside the PoCW protocol.

Status: design approved, implementation pending.
Date: 2026-06-08.

---

## 1. Goal & scope

**Goal.** Given a question (and its answer), output a difficulty score `b` on an interpretable
scale, where difficulty is grounded in **real human test-takers** — not LLMs.

**Why.** PoCW (Proof of Cognitive Work) weights cognitive work by difficulty. Difficulty must be
*human* difficulty to be defensible. v1 calibrated on LLMs and failed (see
`../PoCW-IRT-Calibrator/ARCHIVED.md`).

**Non-goals.** Not a research contribution on its own — it is a **component**. We deliberately keep
it simple (1PL, frozen embeddings, regularized head). No 2PL, no 4PL, no end-to-end fine-tuning as
the default.

**Key constraint (data size).** We have hundreds–few-thousand labeled items. In this regime the
bottleneck is **label count, not compute** → bigger models overfit. "Best results" here means
**clean labels + strong frozen embeddings + a regularized head + rigorous validation**, NOT a
larger model.

---

## 2. Approach

```
                       ┌───────────────────────────────────────────┐
 question + answer ──► │ PREDICTOR (this repo's model)             │ ─► b_pred
                       │   embed(frozen, strong) → regularized head │
                       │   trained on HUMAN difficulty.  LLM-FREE.  │
                       └───────────────────────────────────────────┘
                       ┌───────────────────────────────────────────┐
 question + answer ──► │ LLM BRANCH (local ~14B, e.g. qwen2.5:14b)  │ ─► b_llm
                       │   zero-shot difficulty estimate            │
                       └───────────────────────────────────────────┘

   b_final = w · b_llm + (1 − w) · b_pred            # w ∈ [0,1], chosen empirically
```

- **Training**: difficulty labels are derived from human responses.
- **Inference**: the predictor needs **only text** (response-free). This is the defensible framing:
  *difficulty is calibrated on real humans; the model only learns to predict it from text.*
- The predictor branch is **LLM-free by design** so the human-vs-LLM ensemble stays honest and so
  the answer to "is this just an LLM?" is concretely "no — there is a human-calibrated branch".

---

## 3. Data

### 3.1 Sources (HuggingFace, open, no form)

| Dataset | Use |
|---|---|
| `mgor/protobowl-11-13` (config `questions`, 782 items) | question text, answer, category, ordinal level |
| `mgor/protobowl-11-13` (config `progressive-clues`, 3042) | clue-level text, `qc_id` join key |
| `mgor/protobowl-11-13-agent-responses` (~130 agent splits) | per-agent `score` (0/1) per `qc_id` |

Agent splits are named: `{1,2,3,5,10,15}-players_g*` = **human** teams; the rest
(`openai-gpt-4o_1shot`, `meta-llama-3-70b_1shot`, `mistral-7b_1shot`, …) = **~70 AI** systems.

Join chain: `agent-responses.qc_id → progressive-clues.qc_id → orig_qid → questions.qid`.

### 3.2 Human difficulty label (the target)

For each question `q`:

```
human_correct(q) = mean( score )  over all rows from HUMAN agent splits for q's clue(s)
p = clip(human_correct(q), ε, 1−ε)
b(q) = logit(1 − p) = ln( p / (1 − p) ) · (−1)        # higher b ⇒ harder
```

- This is the **Rasch (1PL) difficulty up to scale** — `logit` of item facility. A full py-irt
  Rasch fit is **not** used by default (false precision at this noise level; it won't move RMSE).
- **Granularity decision**: label at the **question level** (use the full question text → one `b`),
  because KaL/PoCW questions are standalone items, not progressive clues. Aggregate human responses
  to the question (use the fullest-information clue / pool all clues of the question — fixed in
  `build_labels.py`, documented there).
- **Quality filter**: drop questions with too few human responses (min N, e.g. ≥ 5) — noisy labels
  cap achievable accuracy regardless of model.

### 3.3 LLM-calibrated difficulty (for comparison only, free)

Same construction but over the **AI agent splits** → `b_llm_pop(q)`. Used **only** in exp3
(human-b vs llm-b). Not used to train the predictor.

---

## 4. Pipeline / modules (`src/irt_difficulty/`)

| Module | Responsibility | Output |
|---|---|---|
| `data/download.py` | pull the 3 HF datasets to `data/raw/` | raw parquet/jsonl |
| `data/build_labels.py` | join + aggregate human responses → `b(q)`; also `b_llm_pop(q)` | `data/processed/labels.parquet` |
| `data/build_features.py` | `embed("question + answer")` with frozen `bge-large`/`e5-large` | `data/processed/embeddings.npy` |
| `models/predictor.py` | fit + predict regularized head (Ridge / XGBoost-reg) on embeddings → `b` | `models/predictor.joblib` |
| `models/llm_branch.py` | local Ollama HTTP, zero-shot `b` estimate (reused from v1 Exp1) | `b_llm` |
| `models/ensemble.py` | `w·b_llm + (1−w)·b_pred`; `fit_weight()` grid-searches `w` on val | chosen `w*` |
| `train.py` | orchestrate labels → features → CV → fit → save | trained artifacts |
| `evaluate.py` | metrics, CV, cross-distribution, by-domain | reports + plots |

**Input representation**: `"{question}\n\nAnswer: {answer_primary}"`. Quizbowl is open-answer →
**no choices**. (When the model is later applied to MC questions in KaL, choices are appended if
present — handled in a single `format_input()` helper.)

**Embedder**: default `BAAI/bge-large-en-v1.5` (1024-d, frozen). Fallback `bge-small` for speed
during dev. Frozen — we never fine-tune the encoder by default.

**Head**: `Ridge` (strong L2) as the robust default; `XGBoost` with heavy regularization
(`max_depth≤4`, `subsample`, `reg_lambda`) as an alternative. Selected by CV. **No** deep head.

---

## 5. Experiments (`experiments/`) — all plots WHITE background

Plot style: `matplotlib` white background, `seaborn-v0_8-whitegrid`, publication-quality, saved to
`experiments/plots/*.png` at ≥150 dpi.

### exp1 — Predictor vs LLM (`exp1_predictor_vs_llm/`)
Compare `b_pred` and `b_llm` against held-out **human** `b`.
- Metrics: Pearson `r`, Spearman `ρ`, RMSE, MAE — for predictor alone, LLM alone, and the blend.
- Plot: scatter `b_human` vs each estimate + identity line; bar chart of `r`/RMSE per method.
- The **weight sweep**: `r(b_final, b_human)` as a function of `w ∈ [0,1]` → the curve that
  justifies the chosen `w*` (your "15% LLM" / "55% LLM"). **This is the headline deliverable.**

### exp2 — Cross-dataset generalization (`exp2_cross_dataset/`)
Apply the trained predictor to a **different** question set (e.g. ARC, MMLU sample, or KaL's own
questions) to test domain transfer (the #1 risk).
- Report distribution of predicted `b`, sanity checks vs known easy/hard splits (ARC Easy vs
  Challenge), and qualitative examples (easiest/hardest predicted).
- Plot: predicted-`b` histograms per source; ARC Easy vs Challenge separation.

### exp3 — human-b vs LLM-b (`exp3_llmb_vs_humanb/`)
The thesis's direct answer to "is difficulty just an LLM artifact?". Using the same Protobowl items,
compute human-calibrated `b` and LLM-population-calibrated `b_llm_pop` (from the ~70 AI agents).
- Metrics: correlation, mean shift, per-domain divergence; which items humans find hard but LLMs
  find easy (and vice-versa).
- Plot: `b_human` vs `b_llm_pop` scatter colored by category; difference distribution; the
  "great minds think alike?" quadrant plot.

---

## 6. Serving — drop-in PoCW sidecar (`serving/predictor_service.py`)

Must honor the **existing** contract used by `PoCW/predictor/predictor_service.py` so the oracle
service needs no change:

```
POST /predict  {question, choices=[], theta=0.0}
            →  {a, b, c, d, p_correct, difficulty, discrimination}
```

Mapping for a 1PL model:
- `b` = predicted human difficulty (the real output).
- `a` = 1.0 (1PL fixes discrimination).
- `c` = 0.0, `d` = 1.0 (no guessing/upper-asymptote in 1PL).
- `p_correct` = `sigmoid(theta − b)`.
- `difficulty`, `discrimination` = human-readable labels derived from `b`.
- **Optional** `ensemble=true` flag → blends in the LLM branch with configured `w*`.

`GET /health` → `{status, model_loaded}` (unchanged).

Migration: build the new model, drop it into `PoCW/predictor/model/`, restart the sidecar — same
port (3001), same API. No TypeScript changes.

---

## 7. Validation & success criteria

- **Honesty over R².** Predicting human difficulty from text is known-hard (BEA shared task: modest
  RMSE gains). Success = a **defensible, well-validated** method with honest numbers, not high R².
- **Cross-distribution validation is mandatory.** CV *within* quizbowl will look optimistic and
  mislead. Always also report on a held-out *different* distribution (exp2).
- Report: 5-fold CV (Pearson/Spearman/RMSE), by-domain breakdown, and the predictor/LLM/blend
  ablation with the `w` sweep.
- Baseline to beat: trivial mean predictor (`b = mean`), and sentence-length heuristic.

---

## 8. Open decisions (defaults chosen, revisit if needed)

| Decision | Default |
|---|---|
| Label granularity | question-level (782); clue-level only if 782 proves too few |
| Embedder | `bge-large-en-v1.5` frozen |
| Head | Ridge (robust); XGBoost-reg as alternative, pick by CV |
| min human responses / item | 5 |
| LLM branch model | local `qwen2.5:14b` via Ollama |
| `w` (ensemble) | chosen by `fit_weight()` on validation; not hard-coded |

---

## 9. Build order

1. `download.py` → pull 3 datasets, verify joins on a small slice.
2. `build_labels.py` → human `b` (+ `b_llm_pop`); inspect distribution (must NOT be collapsed).
3. `build_features.py` → embeddings.
4. `predictor.py` + `train.py` → CV, fit, save. **Gate: is `b` predictable above the mean baseline?**
5. `llm_branch.py` + `ensemble.py` → `w` sweep.
6. exp1, exp3 (same data), then exp2 (cross-dataset).
7. `serving/predictor_service.py` → drop into PoCW.
