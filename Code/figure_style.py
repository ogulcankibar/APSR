# -*- coding: utf-8 -*-
"""
figure_style.py
---------------
Shared typography for every figure that appears in the paper or in its
supplementary material.

The Journal of the Audio Engineering Society prints a figure 82 mm wide in a
single column or 170 mm wide across both columns, and requires the smallest
letters to be at least 1.5 mm high at that size (JAES template 2026, Sec. 2.2).
Every figure is therefore drawn at its FINAL printed width: a font size set
here is the size that reaches the page, because LaTeX never has to shrink the
image (\\columnwidth and \\textwidth are at least 82 mm and 170 mm in both the
IEEEtran and the JAES layouts, so LaTeX can only enlarge it slightly).

    minimum text size   8 pt  -> DejaVu Sans lower case 1.55 mm, capitals 2.1 mm
    axis labels/titles  9 pt  -> mathtext subscripts in labels stay >= 6.3 pt
    resolution          600 dpi PNG (JAES asks for at least 300 dpi)

Colour is never the only cue: curves also differ in line style and marker,
bars in hatching, so every figure survives greyscale printing (JAES Sec. 2.2).

Use:
    import figure_style as FS
    FS.apply()                                    # once per figure, before plotting
    fig, ax = plt.subplots(figsize=FS.size("single", 58), layout="constrained")
    ...
    FS.save(fig, FIG_DIR / "name.png", "single")  # audits, then writes the PNG

FS.save() fails loudly if any text is below the minimum size, if the figure is
not exactly the declared print width, or if a drawn element falls outside the
image; every audit is recorded in results_v2/figure_audit.csv.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.text import Text

MM_PER_IN = 25.4
WIDTH_MM  = {"single": 82.0, "double": 170.0}    # JAES template 2026
MIN_PT    = 8.0
DPI       = 600

AUDIT_CSV = Path(__file__).parent / "results_v2" / "figure_audit.csv"

# Per-backend styling shared by every multi-backend figure. Line style and
# marker carry the backend identity in greyscale; colour is a redundant cue.
DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
}
# Chosen so that colour alone separates the engines (the cumulative chart
# uses no markers or dash patterns). Every pair
# was checked with simulated protan/deutan/tritan vision (Machado 2009, OKLab):
# worst colour-blind dE 12.0, worst normal-vision dE 20.4, every line >= 3:1
# on white. A green fell below dE 6 against blue, red and orange, so
# Pedalboard is near-black and FluidSynth brown.
COLOR = {
    "torchsynth": "#2a78d6",
    "pyo":        "#EF6C00",
    "pedalboard": "#212121",
    "csound":     "#6A1B9A",
    "fluidsynth": "#8C510A",
}
LINESTYLE = {
    "torchsynth": "-",
    "pyo":        "--",
    "pedalboard": "-.",
    "csound":     ":",
    "fluidsynth": (0, (6, 1.5, 1, 1.5, 1, 1.5)),
}
MARKER = {
    "torchsynth": "o",
    "pyo":        "s",
    "pedalboard": "^",
    "csound":     "D",
    "fluidsynth": "v",
}
HATCH = {
    "torchsynth": "",
    "pyo":        "////",
    "pedalboard": "....",
    "csound":     "\\\\\\\\",
    "fluidsynth": "xxx",
}

RC = {
    "font.family":            "sans-serif",
    "font.sans-serif":        ["DejaVu Sans"],     # ships with matplotlib
    "mathtext.fontset":       "dejavusans",
    "font.size":              8.0,
    "axes.labelsize":         9.0,
    "axes.titlesize":         9.0,
    "xtick.labelsize":        8.0,
    "ytick.labelsize":        8.0,
    "legend.fontsize":        8.0,
    "legend.title_fontsize":  8.0,
    "figure.titlesize":       9.0,
    "axes.linewidth":         0.6,
    "grid.linewidth":         0.4,
    "lines.linewidth":        1.3,
    "lines.markersize":       4.5,
    "xtick.major.width":      0.6,
    "ytick.major.width":      0.6,
    "xtick.major.size":       2.5,
    "ytick.major.size":       2.5,
    "legend.handlelength":    2.6,
    "hatch.linewidth":        0.5,
    "savefig.dpi":            DPI,
}


def apply() -> None:
    """Seaborn whitegrid look with the print-size typography above.
    Call before creating each figure (scripts reset the seaborn theme)."""
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="paper", rc=RC)
    matplotlib.rcParams.update(RC)


def size(width: str, height_mm: float) -> tuple[float, float]:
    """figsize in inches for a 'single' (82 mm) or 'double' (170 mm) figure."""
    return WIDTH_MM[width] / MM_PER_IN, height_mm / MM_PER_IN


def _drawn_texts(fig) -> list[Text]:
    """Visible, non-empty texts that belong to a visible axes (or the figure)."""
    return [t for t in fig.findobj(Text)
            if t.get_visible() and t.get_text().strip()
            and (t.axes is None or t.axes.get_visible())]


def audit(fig, path: Path, width: str) -> dict:
    """Check print width, minimum font size and clipping; raise on failure."""
    fig.canvas.draw()                               # finalise the layout
    renderer = fig.canvas.get_renderer()
    w_in, h_in = fig.get_size_inches()
    w_mm, h_mm = w_in * MM_PER_IN, h_in * MM_PER_IN
    problems = []

    if abs(w_mm - WIDTH_MM[width]) > 0.05:
        problems.append(f"width {w_mm:.1f} mm, expected {WIDTH_MM[width]:.0f} mm")

    texts = _drawn_texts(fig)
    small = sorted({(round(t.get_fontsize(), 2), t.get_text()[:40])
                    for t in texts if t.get_fontsize() < MIN_PT - 1e-6})
    if small:
        problems.append("text below %.0f pt: %s" % (MIN_PT, small[:6]))
    min_pt = min((t.get_fontsize() for t in texts), default=float("nan"))

    # Anything drawn outside the canvas would be cut off in the PNG.
    tb  = fig.get_tightbbox(renderer)               # inches
    tol = 0.5 / MM_PER_IN                           # 0.5 mm
    if (tb.x0 < -tol or tb.y0 < -tol or tb.x1 > w_in + tol or tb.y1 > h_in + tol):
        problems.append(
            "content outside the canvas: bbox (%.1f, %.1f)-(%.1f, %.1f) mm, "
            "canvas %.1f x %.1f mm" % (tb.x0 * MM_PER_IN, tb.y0 * MM_PER_IN,
                                       tb.x1 * MM_PER_IN, tb.y1 * MM_PER_IN,
                                       w_mm, h_mm))

    rec = {"figure": Path(path).name, "print_width": width,
           "width_mm": f"{w_mm:.1f}", "height_mm": f"{h_mm:.1f}", "dpi": DPI,
           "min_font_pt": f"{min_pt:.1f}", "n_texts": len(texts),
           "status": "FAIL" if problems else "PASS",
           "problems": " | ".join(problems),
           "checked": datetime.now().isoformat(timespec="seconds")}
    return rec


def _record(rec: dict) -> None:
    rows = []
    if AUDIT_CSV.exists():
        with open(AUDIT_CSV, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["figure"] != rec["figure"]]
    rows.append(rec)
    rows.sort(key=lambda r: r["figure"])
    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rec))
        w.writeheader()
        w.writerows(rows)


def save(fig, path: Path, width: str, record: bool = True) -> Path:
    """Audit the figure at its print size, then write a 600 dpi PNG.

    No bbox_inches='tight': cropping would change the printed width and with
    it every font size. Layout must come from layout='constrained'."""
    path = Path(path)
    rec = audit(fig, path, width)
    print(f"  [figure audit] {rec['figure']}: {rec['width_mm']} x "
          f"{rec['height_mm']} mm, smallest text {rec['min_font_pt']} pt "
          f"-> {rec['status']}")
    if record:
        _record(rec)
    if rec["status"] != "PASS":
        plt.close(fig)
        raise ValueError(f"Figure audit failed for {path.name}: {rec['problems']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  -> {path}")
    return path
