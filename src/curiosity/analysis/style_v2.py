"""Figure style v2 (Dec 6, 2026): slides (figures/slides/) and paper v2 (figures/paper_v2/).

Shared rules (the user's spec):
- Gaps are always "method minus RAND", with RAND as a labeled dashed gray zero line; lower is better,
  and the axis says so.
- Each seed is a dot; the mean is a short bar. Hollow markers = exploratory; filled = pre-set results.
- One saturated color, T-LEARN's (#2F5D8A); every other method in grays; RAND a dashed gray line.
- No titles; plain-word axis labels; Lato if installed, else Open Sans (kept: the user's choice).
- Font sizes: slides nothing under 12 pt; paper figures 8-9 pt (CLAUDE.md, AAAI).
- Slides: PNG at 300 dpi on #FAFAFA, saved at exactly the requested size (no tight bounding box).
- Paper: vector PDF (plus a PNG preview) at exact AAAI widths (column 3.3 in, full 7 in).
The old style (analysis/style.py) and the old figures are kept unchanged.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from curiosity.analysis.style import meta  # noqa: E402  (PDFs without a creation date)

TLEARN = "#2F5D8A"
GRAY_DARK = "#4D4D4D"   # other methods' markers
GRAY_MID = "#8C8C8C"    # RAND's line, secondary marks
GRAY_LIGHT = "#C8C8C8"  # separators, grid
INK = "#1F1F1F"
SLIDE_BG = "#FAFAFA"
FONT_PT = 12  # set by setup(): 12 for slides, 8 for paper figures
LABEL_PT = 12  # axis labels and panel headers: 12 slides, 9 paper
MS = 6.5  # seed-dot size: 6.5 slides, 3.6 paper
COL_W, FULL_W = 3.3, 7.0


def font_family() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ("Lato", "Open Sans", "Noto Sans", "Liberation Sans", "DejaVu Sans"):
        if f in names:
            return f
    return "sans-serif"


def setup(kind: str) -> None:
    """kind: "slide" (12 pt) or "paper" (8-9 pt)."""
    global FONT_PT, LABEL_PT, MS
    FONT_PT, LABEL_PT, MS = (12, 12, 6.5) if kind == "slide" else (8, 9, 3.6)
    bg = SLIDE_BG if kind == "slide" else "white"
    lw = 0.8 if kind == "slide" else 0.6
    plt.rcParams.update({
        "font.family": font_family(), "font.size": FONT_PT, "axes.labelsize": LABEL_PT,
        "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "axes.titlesize": LABEL_PT, "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg,
        "axes.edgecolor": GRAY_MID, "axes.linewidth": lw, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": lw, "ytick.major.width": lw,
        "xtick.major.size": 3 if kind == "slide" else 2.5, "ytick.major.size": 3 if kind == "slide" else 2.5,
        "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 1.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def figure(w: float, h: float, **kw):
    return plt.subplots(figsize=(w, h), layout="constrained", **kw)


def rand_line(ax, orient: str = "h", label: bool = True, pos: float = 0.0, text: str = "RAND", where: str = "end"):
    """RAND as a dashed gray reference line at `pos` (0 for gaps), labeled in ink-gray."""
    lw = 1.2 if FONT_PT >= 12 else 0.9
    if orient == "h":
        ax.axhline(pos, color=GRAY_MID, lw=lw, ls=(0, (5, 3)), zorder=1)
        if label:
            x = 1.0 if where == "end" else 0.0
            ax.annotate(text, (x, pos), xycoords=("axes fraction", "data"), xytext=(2 if where == "end" else 2, 3),
                        textcoords="offset points", ha="right" if where == "end" else "left", va="bottom",
                        color=GRAY_MID, fontsize=FONT_PT)
    else:
        ax.axvline(pos, color=GRAY_MID, lw=lw, ls=(0, (5, 3)), zorder=1)
        if label:
            ax.annotate(text, (pos, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", ha="left", va="top", color=GRAY_MID, fontsize=FONT_PT)


def seed_dots(ax, x, values, color, filled: bool, orient: str = "v", width: float = 0.32, ms: float | None = None,
              jitter: float = 0.0, zorder: int = 3):
    """Each seed a dot (filled = pre-set, hollow = exploratory) and the mean as a short bar."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    off = (np.linspace(-jitter, jitter, len(v)) if len(v) > 1 else np.zeros(1)) if jitter else np.zeros(len(v))
    face = color if filled else "white"
    ms = MS if ms is None else ms
    mew, blw = (1.3, 2.2) if FONT_PT >= 12 else (0.8, 1.4)
    if orient == "v":
        ax.plot(x + off, v, "o", ms=ms, mfc=face, mec=color, mew=mew, ls="none", zorder=zorder)
        ax.plot([x - width, x + width], [v.mean()] * 2, color=color, lw=blw, zorder=zorder - 1, solid_capstyle="butt")
    else:
        ax.plot(v, x + off, "o", ms=ms, mfc=face, mec=color, mew=mew, ls="none", zorder=zorder)
        ax.plot([v.mean()] * 2, [x - width, x + width], color=color, lw=blw, zorder=zorder - 1, solid_capstyle="butt")


def save_slide(fig, name: str, size: tuple[float, float], out_dir: str = "figures/slides") -> str:
    os.makedirs(out_dir, exist_ok=True)
    fig.set_size_inches(*size)
    p = os.path.join(out_dir, f"{name}.png")
    fig.savefig(p, dpi=300, metadata=meta(p))  # no tight bbox: exactly size x 300 px
    plt.close(fig)
    return p


def save_paper(fig, name: str, out_dir: str = "figures/paper_v2") -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, dpi=300, metadata=meta(p))
        out.append(p)
    plt.close(fig)
    return out
