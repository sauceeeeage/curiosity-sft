"""Figure style v2 (Dec 6, 2026): slides (figures/slides/) and paper v2 (figures/paper_v2/).

Shared rules (the user's spec):
- Gaps are always "method minus RAND", with RAND as a labeled dashed gray zero line; lower is better,
  and the axis says so.
- Each seed is a dot; the mean is a short bar. Hollow markers = exploratory; filled = pre-set results.
- One saturated color, T-LEARN's (#2F5D8A); every other method in grays; RAND a dashed gray line.
- No titles; plain-word axis labels; Lato if installed, else Open Sans; nothing under 12 pt at final size.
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

TLEARN = "#2F5D8A"
GRAY_DARK = "#4D4D4D"   # other methods' markers
GRAY_MID = "#8C8C8C"    # RAND's line, secondary marks
GRAY_LIGHT = "#C8C8C8"  # separators, grid
INK = "#1F1F1F"
SLIDE_BG = "#FAFAFA"
FONT_PT = 12
COL_W, FULL_W = 3.3, 7.0


def font_family() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ("Lato", "Open Sans", "Noto Sans", "Liberation Sans", "DejaVu Sans"):
        if f in names:
            return f
    return "sans-serif"


def setup(kind: str) -> None:
    """kind: "slide" or "paper"."""
    bg = SLIDE_BG if kind == "slide" else "white"
    plt.rcParams.update({
        "font.family": font_family(), "font.size": FONT_PT, "axes.labelsize": FONT_PT,
        "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "axes.titlesize": FONT_PT, "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg,
        "axes.edgecolor": GRAY_MID, "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 1.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def figure(w: float, h: float, **kw):
    return plt.subplots(figsize=(w, h), layout="constrained", **kw)


def rand_line(ax, orient: str = "h", label: bool = True, pos: float = 0.0, text: str = "RAND", where: str = "end"):
    """RAND as a dashed gray reference line at `pos` (0 for gaps), labeled in ink-gray."""
    if orient == "h":
        ax.axhline(pos, color=GRAY_MID, lw=1.2, ls=(0, (5, 3)), zorder=1)
        if label:
            x = 1.0 if where == "end" else 0.0
            ax.annotate(text, (x, pos), xycoords=("axes fraction", "data"), xytext=(2 if where == "end" else 2, 3),
                        textcoords="offset points", ha="right" if where == "end" else "left", va="bottom",
                        color=GRAY_MID, fontsize=FONT_PT)
    else:
        ax.axvline(pos, color=GRAY_MID, lw=1.2, ls=(0, (5, 3)), zorder=1)
        if label:
            ax.annotate(text, (pos, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", ha="left", va="top", color=GRAY_MID, fontsize=FONT_PT)


def seed_dots(ax, x, values, color, filled: bool, orient: str = "v", width: float = 0.32, ms: float = 6.5,
              jitter: float = 0.0, zorder: int = 3):
    """Each seed a dot (filled = pre-set, hollow = exploratory) and the mean as a short bar."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    off = (np.linspace(-jitter, jitter, len(v)) if len(v) > 1 else np.zeros(1)) if jitter else np.zeros(len(v))
    face = color if filled else "white"
    if orient == "v":
        ax.plot(x + off, v, "o", ms=ms, mfc=face, mec=color, mew=1.3, ls="none", zorder=zorder)
        ax.plot([x - width, x + width], [v.mean()] * 2, color=color, lw=2.2, zorder=zorder - 1, solid_capstyle="butt")
    else:
        ax.plot(v, x + off, "o", ms=ms, mfc=face, mec=color, mew=1.3, ls="none", zorder=zorder)
        ax.plot([v.mean()] * 2, [x - width, x + width], color=color, lw=2.2, zorder=zorder - 1, solid_capstyle="butt")


def save_slide(fig, name: str, size: tuple[float, float], out_dir: str = "figures/slides") -> str:
    os.makedirs(out_dir, exist_ok=True)
    fig.set_size_inches(*size)
    p = os.path.join(out_dir, f"{name}.png")
    fig.savefig(p, dpi=300)  # no tight bbox: exactly size x 300 px
    plt.close(fig)
    return p


def save_paper(fig, name: str, out_dir: str = "figures/paper_v2") -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, dpi=300)
        out.append(p)
    plt.close(fig)
    return out
