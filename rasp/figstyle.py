"""Figure style matched to the author's template figures (FigS_CERA_*.svg):
Times New Roman text, bold upper-case panel letters, black axes frame, light
grey grid, black-edged bars, dashed red 1:1 lines, SVG text kept editable.

Set the environment variable RWH_FIGSTYLE=nature for journal submission
(Nature Portfolio): sans-serif text (Arial, or Liberation Sans where Arial is
not installed) and bold lower-case panel letters."""
from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# Colours taken from the template SVGs
NAVY = "#14324a"
STEEL = "#4682b4"
SLATE = "#708090"
GREEN = "#228b22"
LIGHT = "#c6d9ea"
RED = "#ff0000"
PALETTE = [NAVY, STEEL, SLATE, GREEN]
SEQ_CMAP = "Blues"

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 18,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 17,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "axes.grid": True,
    "grid.color": "#b0b0b0",
    "grid.alpha": 0.5,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "patch.edgecolor": "black",
    "patch.linewidth": 0.6,
    "patch.force_edgecolor": True,
    "legend.frameon": True,
    "legend.edgecolor": "black",
    "legend.fancybox": True,
    "legend.framealpha": 1.0,
    "lines.markeredgecolor": "black",
    "lines.markeredgewidth": 0.3,
    "scatter.edgecolors": "black",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "svg.fonttype": "none",          # keep text editable in SVG
    "pdf.fonttype": 42,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "figure.dpi": 100,
}


NATURE = os.environ.get("RWH_FIGSTYLE", "").lower() == "nature"
if NATURE:
    RC.update({"font.family": "sans-serif",
               "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
               "mathtext.fontset": "dejavusans"})


def use():
    mpl.rcParams.update(RC)


def panel_letters(axes, x=-0.12, y=1.06, size=26):
    for i, ax in enumerate(list(axes)):
        ax.text(x, y, chr((97 if NATURE else 65) + i), transform=ax.transAxes, fontsize=size,
                fontweight="bold", va="bottom", ha="left")


def one_to_one(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], ls=(0, (3.7, 1.6)), color=RED, lw=2, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)


def stat_box(ax, text, loc=(0.03, 0.97)):
    ax.text(*loc, text, transform=ax.transAxes, va="top", ha="left",
            fontsize=18, bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                   ec="black", lw=0.8))


def save(fig, path_stem):
    """Save SVG (editable vector), PDF (vector) and a 300-dpi PNG preview."""
    fig.savefig(f"{path_stem}.svg")
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png", dpi=300)
    plt.close(fig)
