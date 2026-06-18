"""Generate a clean architecture-diagram thumbnail for the RAG demo portfolio tile."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(12, 6.75), dpi=110)
ax.set_xlim(0, 120)
ax.set_ylim(0, 67.5)
ax.axis("off")
fig.patch.set_facecolor("#0f1115")
ax.set_facecolor("#0f1115")

GREEN = "#14a800"
BOX = "#1b1f27"
EDGE = "#2c333f"
TXT = "#e6e9ee"
SUB = "#9aa4b2"


def box(x, y, w, h, title, sub=None, accent=False):
    fc = "#13301a" if accent else BOX
    ec = GREEN if accent else EDGE
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
            linewidth=1.6, edgecolor=ec, facecolor=fc, mutation_aspect=1,
        )
    )
    ax.text(x + w / 2, y + h / 2 + (1.6 if sub else 0), title, ha="center", va="center",
            color=TXT, fontsize=11.5, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 2.2, sub, ha="center", va="center",
                color=SUB, fontsize=8.5)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.6, color=GREEN))


# Title
ax.text(4, 62, "RAG Knowledge Assistant", color=TXT, fontsize=20, fontweight="bold")
ax.text(4, 57.2, "Hybrid retrieval (vector + full-text · RRF)  ·  grounded answers with citations  ·  retrieval eval",
        color=SUB, fontsize=10.5)

# Ingestion row
box(4, 40, 20, 9, "Documents", "PDF / HTML / text")
box(30, 40, 20, 9, "Chunk + Embed", "sentence-transformers (local)")
box(56, 40, 26, 9, "Vector Store", "SQLite (offline) / pgvector", accent=True)
arrow(24, 44.5, 30, 44.5)
arrow(50, 44.5, 56, 44.5)

# Query row
box(4, 22, 20, 9, "User query", None)
box(30, 22, 22, 9, "Hybrid Retrieval", "vector + full-text")
box(58, 22, 22, 9, "RRF Fusion", "rank fusion, top-k")
box(88, 22, 26, 9, "Answer + [n] citations", "Claude / extractive", accent=True)
arrow(24, 26.5, 30, 26.5)
arrow(52, 26.5, 58, 26.5)
arrow(80, 26.5, 88, 26.5)

# store feeds retrieval
arrow(69, 40, 41, 31)

# Eval footer
box(30, 5, 52, 8, "Retrieval Eval", "Recall@k  ·  Precision@k  ·  MRR")
arrow(52, 22, 52, 13)

plt.savefig("reports/architecture.png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.3)
print("saved -> reports/architecture.png")
