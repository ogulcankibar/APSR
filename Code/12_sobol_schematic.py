# -*- coding: utf-8 -*-
"""
12_sobol_schematic.py
---------------------
Draws the Variance Test schematic (main paper, "Per-cell variance of the
Variance Test") at its final JAES print width of one column, 82 mm, so that every
letter meets the journal's minimum size of 1.5 mm.

Content: K stacked rows, one per conditioned Sobol
clip; a highlighted cell c whose value is followed down the stack; the
per-cell variance v_c taken across the K rows; and their sum over all cells,
which is V_{m,i} (Eq. 3). Row labels use the paper's index k = 1..K rather than
K_1..K_128, and the cell value is written F_{m,i,k}(c), with the subscripts of
Eq. 3.

Pure drawing — no data, no rendering.

Output: ../figures/sobol_variance_schematic.png

Usage:
    python 12_sobol_schematic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import figure_style as FS
import runlog

FIG_DIR = ROOT.parent / "figures"
OUT     = FIG_DIR / "sobol_variance_schematic.png"

RED   = "#C62828"
BLACK = "#212121"

W_MM, H_MM = FS.WIDTH_MM["single"], 60.0
X0, X1     = 3.0, 63.0          # row strip, mm
CELL_W     = 8.0                # highlighted cell width, mm
ROW_H      = 6.5
ROWS = [                        # (label, bottom y in mm, waveform)
    ("$k = 1$", 46.0, "saw"),
    ("$k = 2$", 36.0, "square"),
    ("$k = 3$", 26.0, "square_inv"),
    ("$k = K$", 10.0, "sine"),
]
Y_TOP_LABEL = 54.0              # "cell c" and the v_c definition
Y_DOTS      = 21.5              # rows 4 .. K-1
Y_SUM       = 4.5               # V_i = sum over cells


def waveform(kind: str, x: np.ndarray) -> np.ndarray:
    """Unit-amplitude stand-in for one clip's content along the strip."""
    if kind == "saw":
        period = 7.0
        return 2.0 * ((x - X0) / period % 1.0) - 1.0
    if kind in ("square", "square_inv"):
        period = 13.0
        s = np.where(((x - X0 + 3.0) / period) % 1.0 < 0.5, 1.0, -1.0)
        return -s if kind == "square_inv" else s
    period = 14.0
    return np.sin(2 * np.pi * (x - X0) / period + 0.6)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    log_path = runlog.start("12_sobol_schematic")
    print(f"  Log file: {log_path}\n")

    FS.apply()
    fig = plt.figure(figsize=FS.size("single", H_MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    x = np.linspace(X0 + 0.3, X1 - 0.3, 1200)
    for label, y0, kind in ROWS:
        yc = y0 + ROW_H / 2
        ax.add_patch(Rectangle((X0, y0), X1 - X0, ROW_H, fill=False,
                               ec=BLACK, lw=0.8))
        y = yc + 2.4 * waveform(kind, x)
        if kind.startswith("square"):
            ax.step(x, y, where="mid", color=BLACK, lw=0.8)
        else:
            ax.plot(x, y, color=BLACK, lw=0.8)
        ax.add_patch(Rectangle((X0, y0), CELL_W, ROW_H, fill=False,
                               ec=RED, lw=1.2, zorder=4))
        ax.text(X1 + 2.0, yc, label, ha="left", va="center", fontsize=9)

    # The highlighted cell is followed down the stack of K rows.
    xc = X0 + CELL_W / 2
    tops = [y0 for _, y0, _ in ROWS]
    for upper, lower in zip(tops[:-1], tops[1:]):
        ax.add_patch(FancyArrowPatch((xc, upper - 0.2), (xc, lower + ROW_H + 0.3),
                                     arrowstyle="-|>", mutation_scale=6,
                                     color=RED, lw=0.9, ls=(0, (2.5, 1.5)),
                                     zorder=5))
    # Rows 4 .. K-1 are not drawn.
    ax.text((X0 + CELL_W + X1) / 2, Y_DOTS, r"$\vdots$", ha="center",
            va="center", fontsize=10, color=BLACK)

    ax.text(X0, Y_TOP_LABEL, "cell $c$", ha="left", va="bottom", fontsize=9,
            color=RED)
    ax.text(X1, Y_TOP_LABEL,
            r"$v_c = \mathrm{Var}_{k}\,[\,\mathcal{F}_{m,i,k}(c)\,]$",
            ha="right", va="bottom", fontsize=9, color=RED)
    ax.text(W_MM / 2, Y_SUM,
            r"$V_{m,i} = v_{c_1} + v_{c_2} + \cdots = \sum_{c}\, v_c$",
            ha="center", va="center", fontsize=9, color=BLACK)

    FS.save(fig, OUT, "single")


if __name__ == "__main__":
    main()
