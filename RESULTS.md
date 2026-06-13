# Results — irt-difficulty-2-0

Human-calibrated semantic difficulty predictor. 782 Protobowl/CAIMIRA questions, difficulty
`b = −logit(human accuracy)` from 35 human teams (median 102 responses/question).

## 1. Human difficulty has real spread (fixes v1's collapse)
| | v1 (LLM-calibrated, archived) | **v2 (human-calibrated)** |
|---|---|---|
| `b` std | 0.055 (collapsed) | **1.116** |
| `b` range | [−0.21, +0.21] | **[−4.60, +0.93]** |
| in (−0.1,+0.1) | 93.1% | **1.2%** |

→ `experiments/plots/stage2_b_human_distribution.png`

## 2. Predictor accuracy — improvement sweep
The big lever for quizbowl difficulty is **answer obscurity**: adding the answer's Wikipedia
summary + metadata features, and a stronger embedder.

| Config | Spearman ρ | Pearson r |
|---|---|---|
| question+answer, bge-small (initial) | 0.195 | 0.196 |
| + wiki-summary + metadata, bge-small | 0.325 | 0.303 |
| **+ bge-large** (best) | **0.362** | **0.334** |

**+86% relative** over the initial model. Best = `bge-large : (q+answer+wiki-summary) + features :
Ridge(α=3)`.

## 3. The weighted blend beats either branch alone (exp1 — the headline)
Out-of-fold predictor + zero-shot LLM (qwen2.5:14b), vs human difficulty (z-scored):

| Method | Pearson r | Spearman ρ |
|---|---|---|
| Predictor alone (human-calibrated, LLM-free) | +0.334 | +0.362 |
| LLM alone (qwen2.5:14b) | +0.236 | +0.266 |
| **Blend (w\*=0.37)** | **+0.373** | **+0.389** |

Optimal weight **w\* = 0.37 on the LLM** (≈⅓ LLM, ⅔ predictor), found empirically — the branches are
complementary, and the weight shifts toward whichever branch is stronger.
→ `experiments/plots/exp1_weight_sweep.png`

## 4. Difficulty-gradient tracking (exp2a)
Questions sorted easy→hard by ground-truth human `b`; predictor and qwen2.5:14b overlaid
(calibrated to the human scale). Both track the gradient in the right direction but compressed
toward the mean (regression effect of a modest-correlation estimator); the predictor tracks the
hard end better than the LLM. → `experiments/plots/exp2_difficulty_gradient.png`

| tercile | human b | predictor | qwen2.5:14b |
|---|---|---|---|
| easy | −3.29 | −2.19 | −2.10 |
| medium | −2.00 | −2.06 | −2.06 |
| hard | −0.84 | −1.87 | −1.96 |

## 5. Cross-dataset transfer to ARC (exp2b — the #1 risk)
Transferable model (question+answer, bge-large) trained on quizbowl, applied to ARC:
- ARC-Easy mean b_pred = −2.234 | ARC-Challenge = −2.207
- Δ (challenge − easy) = **+0.026**, Cohen's d = **+0.12** → right direction, **small** magnitude.

Honest: difficulty learned on quizbowl transfers only weakly to a different domain — which is
exactly why the ensemble weights in the domain-general LLM. → `experiments/plots/exp2_cross_dataset_arc.png`

## 6. Human difficulty ≠ LLM difficulty (exp3 — answers the reviewer)
Same 782 items, human `b` vs LLM-population `b` (93 AI agents): **Pearson r = 0.21, ρ = 0.22** →
largely different constructs. Calibrating difficulty on LLMs is not a valid proxy for human
difficulty — exactly why v1 was abandoned.
- Hard for humans / easy for LLMs: *Ming Dynasty, Kingdom of Morocco* (precise fact recall).
- Hard for LLMs / easy for humans: *iCarly, Hansel and Gretel, pi* (common/pop knowledge).

→ `experiments/plots/exp3_human_vs_llm_difficulty.png`

## Honest interpretation
Predicting human difficulty from text is hard (cf. BEA 2024 shared task: r≈0.3–0.4). Our blend
reaches **r≈0.37 / ρ≈0.39**, in that published range. The contribution is a **defensible,
human-grounded, well-validated** method — not a high-R² oracle. The substantive findings: the
blend beats both branches, human≠LLM difficulty, and difficulty transfers weakly across domains.

## Known issue — serving the best model
The best model uses the answer's wiki-summary + metadata features, which a bare sidecar can't
reproduce from `{question, choices}` alone. For PoCW serving, choose: (a) provide the answer's wiki
summary at registration (best accuracy), (b) serve the question+answer-only model (ρ≈0.23,
self-contained), or (c) serve the ensemble (the LLM is already in PoCW). See DESIGN §6.
