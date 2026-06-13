"""Shared plotting style — clean WHITE background, publication quality."""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = {
    "human":     "#2563eb",   # blue
    "llm":       "#dc2626",   # red
    "predictor": "#059669",   # green
    "blend":     "#7c3aed",   # purple
    "neutral":   "#475569",   # slate
}


def set_white_style():
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "savefig.facecolor": "white",
        "axes.edgecolor":    "#cbd5e1",
        "grid.color":        "#e2e8f0",
        "axes.grid":         True,
        "font.family":       "DejaVu Sans",
        "axes.titleweight":  "bold",
        "figure.dpi":        120,
        "savefig.dpi":       160,
        "savefig.bbox":      "tight",
    })


def save(fig, path):
    path = str(path)
    fig.savefig(path)
    plt.close(fig)
    print(f"  plot → {path}", flush=True)
