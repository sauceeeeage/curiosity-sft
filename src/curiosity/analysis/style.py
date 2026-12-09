"""Figure style for the paper: AAAI sizes, 8–9 pt fonts, one fixed look per method.

Method colors are fixed for the whole project (CLAUDE.md §6), so every figure shows a
method in the same color. The 8 chromatic slots are the dataviz reference categorical
palette, in its validated order (adjacent colorblind ΔE ≥ 11.8, light surface). RAND,
the main baseline, is a near-black dashed reference line rather than a 9th hue.
Four slots (orange, aqua, yellow, magenta) are below 3:1 contrast on white, so lines are
also direct-labeled and every figure has a table (results/) behind it.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W, FULL_W = 3.3, 7.0  # inches (AAAI two-column)

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# Fixed for the whole project. Exp 1b/3 methods (LP-solve, GOLD-solve, T-LEARN, T-EXCESS)
# reuse their parent measure's hue with a different line style.
METHOD_STYLE: dict[str, dict] = {
    "rand": {"label": "RAND", "color": INK, "ls": (0, (4, 2))},
    "lp-rel": {"label": "LP-rel", "color": "#257de0", "ls": "-"},
    "high-loss": {"label": "HIGH-LOSS", "color": "#f47230", "ls": "-"},
    "lp-abs": {"label": "LP-abs", "color": "#00b894", "ls": "-"},
    "mid-ppl": {"label": "MID-PPL", "color": "#f2a600", "ls": "-"},
    "wc-adam": {"label": "WC-Adam", "color": "#ee7fac", "ls": "-"},
    "gold-ref": {"label": "GOLD-ref", "color": "#008a17", "ls": "-"},
    "wc-count": {"label": "WC-Count", "color": "#6a4ce2", "ls": "-"},
    "static-e2h": {"label": "STATIC-E2H", "color": "#ec4647", "ls": "-"},
    # Exp 1b: the solve-rate versions share their loss-based parent's hue, dash-dot.
    "lp-solve": {"label": "LP-solve", "color": "#257de0", "ls": (0, (5, 1.5, 1, 1.5))},
    "gold-solve": {"label": "GOLD-solve", "color": "#008a17", "ls": (0, (5, 1.5, 1, 1.5))},
    # Exp 2: WC-Count's own data replayed in other orders: WC-Count's hue, one line style
    # per order (the orders are direct-labeled in F3).
    "order-original": {"label": "original", "color": "#6a4ce2", "ls": "-"},
    "order-shuffled": {"label": "shuffled", "color": "#6a4ce2", "ls": (0, (4, 1.5))},
    "order-reversed": {"label": "reversed", "color": "#6a4ce2", "ls": (0, (1, 1.2))},
    "order-easy-to-hard": {"label": "easy-to-hard", "color": "#6a4ce2", "ls": (0, (5, 1.5, 1, 1.5))},
    # Exp 3 teachers: T-LEARN predicts WC-Count's score (WC-Count's hue), T-EXCESS uses a
    # stronger model's loss as the floor, like GOLD-ref (GOLD-ref's hue); both dashed. The
    # LLM judges have no parent measure and no free hue left, so they are neutral gray
    # (solid, and dashed when blind); F4 labels every method on its axis.
    "t-learn": {"label": "T-LEARN", "color": "#6a4ce2", "ls": (0, (4, 1.5))},
    "t-excess": {"label": "T-EXCESS", "color": "#008a17", "ls": (0, (4, 1.5))},
    "t-llm": {"label": "T-LLM", "color": INK2, "ls": "-"},
    "t-llm-blind": {"label": "T-LLM-BLIND", "color": INK2, "ls": (0, (4, 1.5))},
    "t-llm-shuffled": {"label": "T-LLM-SHUFFLED", "color": INK2, "ls": (0, (1, 1.2))},  # ablation
    # UNIF (added to Exp 1a on Dec 3) and FULL are references like RAND: neutral, not a hue.
    "unif": {"label": "UNIF", "color": INK2, "ls": (0, (1, 1.2))},
    "full": {"label": "FULL", "color": INK, "ls": "-"},
}

# Within-panel highlight for the planted clusters (figures where panels are methods).
PLANTED_STYLE = {"noise": {"label": "NOISE", "color": INK, "ls": "-", "lw": 1.4},
                 "repeat": {"label": "REPEAT", "color": INK, "ls": (0, (3, 1.5)), "lw": 1.4}}
OTHER_CLUSTER = {"color": AXIS, "lw": 0.6}


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.25, "lines.markersize": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "figure.dpi": 150, "axes.titlecolor": INK, "text.color": INK,
    })


# PDFs without a creation date, so a rebuild of unchanged figures leaves the files byte-identical.
PDF_METADATA = {"CreationDate": None}


def meta(path: str):
    """savefig metadata for this path: no CreationDate in PDFs (PNGs carry no date)."""
    return PDF_METADATA if str(path).endswith(".pdf") else None


def save(fig, name: str, out_dir: str = "figures") -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02, metadata=meta(p))
        paths.append(p)
    plt.close(fig)
    return paths


def direct_labels(ax, ends: list[tuple[float, float, str, str]], min_gap: float) -> None:
    """Label line ends: `ends` holds (x_end, y_end, text, color). Labels sit just right of
    the line end, in ink (not the series color), nudged apart vertically by min_gap
    (data units) so they don't collide."""
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for (x, _, text, _), yl in zip(ends, ys):
        ax.annotate(text, xy=(x, yl), xytext=(4, 0), textcoords="offset points", fontsize=7,
                    color=INK, va="center", ha="left", annotation_clip=False)
