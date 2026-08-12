"""Shared colour palette and matplotlib theme for visualearn.

Every plot in the library pulls its colours from here so the whole
package has one consistent, friendly look.
"""

import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgba

# Vibrant, colour-blind-friendly-ish class palette
PALETTE = [
    "#6C5CE7",  # violet
    "#00B894",  # emerald
    "#FF7675",  # coral
    "#0984E3",  # ocean blue
    "#FDCB6E",  # amber
    "#E84393",  # magenta
    "#00CEC9",  # teal
    "#E17055",  # burnt orange
    "#A29BFE",  # lavender
    "#55EFC4",  # mint
]

TEXT = "#2D3436"
MUTED = "#7F8C9B"
GRID = "#E8EAF2"
BG = "#FFFFFF"
PANEL = "#F8F9FE"

# A smooth sequential map (light -> violet) used for heatmaps
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "visualearn_seq", ["#F4F2FF", "#A29BFE", "#6C5CE7", "#341F97"]
)

# Diverging map used for residuals / signed values
DIVERGING = LinearSegmentedColormap.from_list(
    "visualearn_div", ["#0984E3", "#F4F6FB", "#FF7675"]
)


def class_colors(n):
    """Return ``n`` distinct colours, cycling the palette if needed."""
    reps = int(np.ceil(n / len(PALETTE)))
    return (PALETTE * reps)[:n]


def class_cmap(n, alpha=1.0):
    """A ListedColormap with ``n`` class colours (optionally translucent)."""
    return ListedColormap([to_rgba(c, alpha) for c in class_colors(n)])


def apply_theme():
    """Apply the visualearn look to matplotlib globally."""
    mpl.rcParams.update({
        "figure.facecolor": BG,
        "figure.dpi": 90,
        "savefig.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": GRID,
        "legend.fontsize": 9,
        "font.family": "DejaVu Sans",
        "text.color": TEXT,
        "lines.linewidth": 2.2,
        "animation.embed_limit": 60,  # MB, for in-notebook animations
    })


def new_figure(ncols=1, nrows=1, width=6.0, height=4.6, **kwargs):
    """Convenience wrapper that creates a themed figure + axes grid."""
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width * ncols, height * nrows), **kwargs
    )
    fig.set_layout_engine("constrained")
    return fig, axes


def caption(fig, text, on_canvas=False):
    """Add a small explanatory caption under a figure (teaching notes).

    Still figures put it just below the canvas, where the notebook's tight
    bounding box picks it up. Animation frames are saved without one, so
    they pass ``on_canvas=True`` and let the layout engine make room.
    """
    if on_canvas:
        fig.supxlabel(textwrap.fill(text, 80), fontsize=9, color=MUTED)
    else:
        fig.supxlabel(text, fontsize=9, color=MUTED, y=-0.02)
