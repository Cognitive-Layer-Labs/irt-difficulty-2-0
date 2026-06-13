"""Central configuration for irt-difficulty-2-0."""
from __future__ import annotations
import re
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT      = Path(__file__).resolve().parents[2]
DATA_RAW       = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
MODELS_DIR     = REPO_ROOT / "models"
PLOTS_DIR      = REPO_ROOT / "experiments" / "plots"

for _p in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, PLOTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ── HuggingFace datasets (open, no auth) ──────────────────────────────────────
HF_QUESTIONS_DS  = "mgor/protobowl-11-13"
HF_QUESTIONS_CFG = "questions"          # 782 rows: qid, question, answer, category, difficulty
HF_CLUES_CFG     = "progressive-clues"  # 3042 rows: qc_id, orig_qid, full_quiz_question
HF_RESPONSES_DS  = "mgor/protobowl-11-13-agent-responses"  # ~130 configs, one per agent

# Human agent configs look like "1-players_g2", "15-players_g5". Everything else is an AI system.
HUMAN_CONFIG_RE = re.compile(r"^\d+-players_g\d+$")

# ── Label construction ────────────────────────────────────────────────────────
EPSILON          = 1e-2   # clip p_correct away from {0,1} before logit
MIN_HUMAN_RESP   = 5      # drop items with fewer human responses (noisy labels)

# ── Features / model ──────────────────────────────────────────────────────────
# Frozen embedder. Default bge-small (384-d) — healthier dim/sample ratio for ~782 items.
# bge-large-en-v1.5 (1024-d) is available as an upgrade experiment; let CV decide.
EMBEDDER         = "BAAI/bge-small-en-v1.5"
EMBED_BATCH      = 64
RANDOM_SEED      = 42

# ── LLM branch ────────────────────────────────────────────────────────────────
OLLAMA_URL       = "http://localhost:11434"
OLLAMA_MODEL     = "qwen2.5:14b"


def is_human_config(name: str) -> bool:
    return bool(HUMAN_CONFIG_RE.match(name))
