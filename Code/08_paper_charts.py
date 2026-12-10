# -*- coding: utf-8 -*-
"""
08_paper_charts.py
------------------
Charts for the paper and its supplementary material (pure post-processing on
the released result CSVs; ZERO re-rendering). Every figure uses seaborn
styling and the readable parameter labels of param_display.py, and is written
as PNG to ../figures/.

  A1  k_budget_convergence.png          supplementary Fig. S3, 170 mm wide
      Variance Test budget study: external agreement rho(S, V_K) and internal
      stability rho(V_K, V_128) at K = 32/64/128 (visualises Table kconv).

  A2  sensitivity_concentration.png     main paper, 82 mm (one column)
      Cumulative share of total Sweep Test score against parameter count
      (piecewise axis: steps of 5 to 20, of 10 to 50), per backend — how
      few controls carry the measurable influence. (New information: not in
      any table.)

  A3  functional_families.png           supplementary Fig. S1, 170 mm wide
      The same musical function across engines (visualises Table functional).

  A4  ablation_conditioning.png         not used in either document
      Sweep Test rank with vs without -23 LUFS conditioning; gain-family
      parameters highlighted (visualises what conditioning buys).

  A5  ablation_anchor.png               not used in either document
      Sweep Test score at the 0.5 anchor against the 0.25 / 0.75 anchors,
      with the bipolar modulation routings highlighted.

A1-A3 are drawn at their final JAES print width with figure_style.py (text
>= 8 pt at print size, 600 dpi, greyscale-safe line styles and hatching) and
audited on save. A4/A5 keep a free-size
layout because neither document includes them.

Usage:
    python 08_paper_charts.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import spearmanr

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import figure_style as FS
import runlog
from param_display import pretty

RESULTS_ROOT = ROOT / "results_v2"
FIG_DIR      = ROOT.parent / "figures"

SYNTHS   = ["torchsynth", "pyo", "pedalboard", "csound", "fluidsynth"]
_DISPLAY = FS.DISPLAY
PALETTE  = FS.COLOR
KS = [32, 64, 128]

# Parameters whose primary action is level, used to highlight the gain family
_GAIN_KEYS = ("volume", "amplitude", "gain", "level", "mix.", "mixer.",
              "drive", "wet", "attenuation", "expression")


def is_gain_like(name: str) -> bool:
    return any(k in name for k in _GAIN_KEYS)


def load_col(path: Path, col: str) -> dict[str, float]:
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["param_name"]] = float(row[col])
    return out


def sweep(synth: str, sfx: str = "") -> dict[str, float]:
    return load_col(RESULTS_ROOT / synth / f"perturbation_sensitivity{sfx}.csv", "S_i")


def save(fig, name: str) -> None:
    """Free-size save for the charts that neither document includes (A4/A5).
    Paper figures go through FS.save() instead."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out}")


def backend_line(s: str) -> dict:
    """Line style per backend: colour plus line style and marker, so the
    curves stay distinguishable in greyscale print."""
    return dict(color=PALETTE[s], ls=FS.LINESTYLE[s], marker=FS.MARKER[s],
                label=_DISPLAY[s])


# ── A1: Sobol budget convergence ──────────────────────────────────────────────

def chart_k_convergence() -> None:
    ext, internal = {}, {}
    for k in KS:
        p = RESULTS_ROOT / f"validation_summary_K{k}.csv"
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ext.setdefault(row["synth"], {})[k] = float(row["spearman_rho"])
    for s in SYNTHS:
        v128 = load_col(RESULTS_ROOT / s / "sobol_variance_K128.csv", "V_log_stft")
        for k in KS:
            vk = load_col(RESULTS_ROOT / s / f"sobol_variance_K{k}.csv", "V_log_stft")
            names = sorted(set(vk) & set(v128))
            internal.setdefault(s, {})[k] = spearmanr(
                [vk[n] for n in names], [v128[n] for n in names])[0]

    # Supplementary figure* -> full JAES text width (170 mm).
    FS.apply()
    fig, axes = plt.subplots(1, 2, figsize=FS.size("double", 72),
                             layout="constrained")

    # Left: external agreement with the Sweep Test.
    for s in SYNTHS:
        ks = [k for k in KS if k in ext.get(s, {})]
        axes[0].plot(ks, [ext[s][k] for k in ks], **backend_line(s))
    axes[0].set_ylim(0.25, 1.02)
    axes[0].set_ylabel("external agreement\n"
                       r"Spearman $\rho(S,\,V_K)$")

    # Right: distance from the full-budget ranking. Plotted as 1 - rho on a
    # log axis because the four deterministic patches all sit above 0.99 and
    # would otherwise overlap into a single line; K = 128 is omitted since it
    # is the reference (distance exactly 0 by construction).
    for s in SYNTHS:
        ks = [k for k in KS if k != 128 and k in internal.get(s, {})]
        axes[1].plot(ks, [max(1.0 - internal[s][k], 1e-4) for k in ks],
                     **backend_line(s))
    axes[1].set_yscale("log")
    axes[1].set_ylabel("internal distance (log scale)\n"
                       r"$1 - \rho(V_K,\,V_{128})$")

    for ax, ticks in ((axes[0], KS), (axes[1], [k for k in KS if k != 128])):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(k) for k in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Variance Test budget $K$ (values per parameter)"
                      if ax is axes[0] else "Variance Test budget $K$")
    # One shared legend below both panels: inside either panel it would cover
    # FluidSynth's low points.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5,
               frameon=False)
    sns.despine(fig=fig)
    FS.save(fig, FIG_DIR / "k_budget_convergence.png", "double")


# ── A2: sensitivity concentration ─────────────────────────────────────────────

# Fig. 3 x axis: piecewise-linear. Every labelled step
# gets the same width — steps of 5 up to 20, steps of 10 from 20 to 50 — and
# the stretch above 50 is compressed into one step (no labels above 50).
CONC_X_KNOTS = [0, 20, 50, 80]           # parameter count
CONC_X_POS   = [0, 4, 7, 8]              # position on the axis, in steps
CONC_X_TICKS = [0, 5, 10, 15, 20, 30, 40, 50]


def _conc_fwd(x):
    return np.interp(x, CONC_X_KNOTS, CONC_X_POS)


def _conc_inv(p):
    return np.interp(p, CONC_X_POS, CONC_X_KNOTS)


def chart_concentration(log_x: bool = False) -> None:
    """Cumulative share of the total Sweep Test score in rank order.

    Plain solid lines told apart by colour alone — no markers, no dash
    patterns, which print like broken symbols. The engine colours of
    figure_style.COLOR keep colour alone distinct for colour-blind readers.
    The x axis is piecewise linear: steps of 5 up to 20 give the steep curves
    (FluidSynth, Pyo) room to leave the y axis, steps of 10 up to 50 keep
    every 90% crossing (26, 32, 34) on the plot, and the tail above 50 is
    compressed. The legend gives, per engine, how many top-ranked
    parameters reach 90% of the total, and lists the engines in the order
    their curves stack. log_x=True draws a logarithmic x axis instead."""
    curves = []
    for s in SYNTHS:
        vals = np.array(sorted(sweep(s).values(), reverse=True))
        share = np.cumsum(vals) / vals.sum()
        k90 = int(np.searchsorted(share, 0.90) + 1)
        curves.append((s, share, k90, int((vals <= 1e-9).sum())))
    curves.sort(key=lambda c: c[2] / len(c[1]))          # legend in stacking order

    # Main-paper single-column figure -> 82 mm wide at print size.
    FS.apply()
    fig, ax = plt.subplots(figsize=FS.size("single", 72), layout="constrained")
    for s, share, k90, _ in curves:
        x = np.arange(1, len(share) + 1)
        ax.plot(x, share, color=PALETTE[s], lw=1.5, solid_capstyle="round",
                label=f"{_DISPLAY[s]}: {k90} of {len(share)}")
    # Reference line at 90%; explained in the LaTeX caption rather than by
    # in-figure text.
    ax.axhline(0.90, color="#8a8a8a", lw=0.8, ls=(0, (4, 2)), zorder=0)
    if log_x:
        ax.set_xscale("log")
        ax.set_xlim(0.9, 80)
        ax.set_xticks([1, 2, 5, 10, 20, 50])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
    else:
        ax.set_xscale("function", functions=(_conc_fwd, _conc_inv))
        ax.set_xlim(CONC_X_KNOTS[0], CONC_X_KNOTS[-1])
        ax.set_xticks(CONC_X_TICKS)
        ax.set_xticklabels([str(t) for t in CONC_X_TICKS])
        ax.minorticks_off()
    ax.set_xlabel("Number of highest-ranked parameters")
    ax.set_ylabel("Cumulative share of the\ntotal Sweep Test score")
    ax.set_ylim(0, 1.02)
    # Legend below the plot: inside, it would cover the Csound and Pedalboard
    # curves, which cross the lower right of a logarithmic axis.
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
               ncol=2, frameon=False, handlelength=1.5, columnspacing=1.2,
               title="top-ranked parameters reaching 90% of the total",
               title_fontsize=FS.MIN_PT)
    sns.despine(fig=fig)
    FS.save(fig, FIG_DIR / "sensitivity_concentration.png", "single")
    notes = [(s, k90, len(share), nz) for s, share, k90, nz in curves]
    print("     90% reached at k / N (zero-score params):")
    for s, k90, n, nz in notes:
        print(f"       {_DISPLAY[s]:<12} k={k90:>3} of {n:>3}   ({nz} score exactly 0)")


# ── A3: functional families ───────────────────────────────────────────────────

FAMILIES = {
    "Amp-env\nrelease":  {"torchsynth": "adsr1.release", "pyo": "amp.release",
                          "pedalboard": "amp.release", "csound": "amp.release",
                          "fluidsynth": "gen.vol_release"},
    "Amp-env\nattack":   {"torchsynth": "adsr1.attack", "pyo": "amp.attack",
                          "pedalboard": "amp.attack", "csound": "amp.attack",
                          "fluidsynth": "gen.vol_attack"},
    # FluidSynth: the preset's own filter-cutoff and coarse-tuning generators
    # (CC 74, brightness, and the scale-tuning generator have no effect on the
    # Grand Piano preset).
    "Filter\ncutoff":    {"pyo": "flt.cutoff", "pedalboard": "flt.cutoff",
                          "csound": "flt.cutoff", "fluidsynth": "gen.filter_fc"},
    "Filter\nmode":      {"pyo": "flt.type", "pedalboard": "flt.mode",
                          "csound": "flt.type"},
    "Delay\nmix":        {"pyo": "del.mix", "pedalboard": "del.mix",
                          "csound": "del.mix"},
    "Master\ntune":      {"torchsynth": "vco2.tuning", "pyo": "master.tune",
                          "pedalboard": "master.tune", "csound": "master.tune",
                          "fluidsynth": "gen.coarse_tune"},
    "Master\nvolume":    {"pyo": "master.volume", "pedalboard": "master.volume",
                          "csound": "master.volume", "fluidsynth": "cc.expression"},
}


def chart_families() -> None:
    S = {s: sweep(s) for s in SYNTHS}
    fams = list(FAMILIES)
    # Supplementary figure* -> full JAES text width (170 mm).
    FS.apply()
    fig, ax = plt.subplots(figsize=FS.size("double", 62), layout="constrained")
    width = 0.16
    idx = np.arange(len(fams))
    for j, s in enumerate(SYNTHS):
        vals = [S[s].get(FAMILIES[f].get(s, ""), np.nan) for f in fams]
        # Hatching repeats the backend identity for greyscale print.
        ax.bar(idx + (j - 2) * width, [0 if np.isnan(v) else v for v in vals],
               width, color=PALETTE[s], hatch=FS.HATCH[s], edgecolor="white",
               linewidth=0.4, label=_DISPLAY[s])
        for i, v in enumerate(vals):          # mark "module absent"
            if np.isnan(v):
                ax.text(i + (j - 2) * width, 0.012, "–", ha="center",
                        va="bottom", fontsize=FS.MIN_PT, color="grey")
    ax.set_xticks(idx)
    ax.set_xticklabels(fams)
    ax.set_ylabel("Sweep Test score $S_i$")
    ax.set_ylim(0, 1.28)
    ax.legend(ncol=5, loc="upper center", frameon=True)
    sns.despine(fig=fig)
    FS.save(fig, FIG_DIR / "functional_families.png", "double")


# ── A4: conditioning ablation ─────────────────────────────────────────────────

def chart_conditioning() -> None:
    from matplotlib.lines import Line2D
    from scipy.stats import rankdata

    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    fig.subplots_adjust(wspace=0.75)
    for ax, s in zip(axes, ["pedalboard", "torchsynth"]):
        base, abl = sweep(s), sweep(s, "_nocond")
        names = sorted(set(base) & set(abl))
        rb = rankdata(-np.array([base[n] for n in names]), method="average")
        ra = rankdata(-np.array([abl[n] for n in names]), method="average")
        shift = rb - ra
        show = np.argsort(-np.abs(shift))[:12]
        show = show[np.argsort(rb[show])]

        labels, colours = [], []
        for row, i in enumerate(show):
            col = "#C62828" if is_gain_like(names[i]) else "#546E7A"
            ax.plot([rb[i], ra[i]], [row, row], color=col, lw=1.6, alpha=0.8,
                    zorder=1)
            ax.scatter([rb[i]], [row], s=30, color=col, zorder=2)
            ax.scatter([ra[i]], [row], s=38, color=col, marker="D", zorder=2)
            labels.append(pretty(names[i]))
            colours.append(col)
        ax.set_yticks(range(len(show)))
        ax.set_yticklabels(labels, fontsize=7.5)
        for tick, col in zip(ax.get_yticklabels(), colours):
            tick.set_color(col)
        ax.invert_yaxis()
        ax.set_xlim(0, max(len(names), 60) + 2)
        ax.set_xlabel("Sweep Test rank  (1 = most sensitive)")
        ax.set_title(_DISPLAY[s], fontsize=10)
    handles = [
        Line2D([], [], marker="o", ls="", color="#546E7A", ms=6,
               label="rank with $-23$ LUFS conditioning"),
        Line2D([], [], marker="D", ls="", color="#546E7A", ms=6,
               label="rank without conditioning"),
        Line2D([], [], marker="s", ls="", color="#C62828", ms=6,
               label="level / gain-family parameter"),
    ]
    fig.legend(handles=handles, fontsize=8, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.06), frameon=False)
    sns.despine(fig=fig, left=True)
    save(fig, "ablation_conditioning.png")


# ── A5: anchor robustness ─────────────────────────────────────────────────────

def chart_anchors() -> None:
    base = sweep("torchsynth")
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1), sharey=True)
    for ax, (sfx, lab) in zip(axes, [("_a25", "0.25"), ("_a75", "0.75")]):
        other = sweep("torchsynth", sfx)
        names = sorted(set(base) & set(other))
        x = np.array([base[n] for n in names])
        y = np.array([other[n] for n in names])
        bip = np.array([n.startswith("mm.") and n.endswith("p") for n in names])
        rho = spearmanr(x, y)[0]
        ax.scatter(x[~bip], y[~bip], s=26, color="#607D8B", alpha=0.75,
                   edgecolors="none", label="other parameters")
        ax.scatter(x[bip], y[bip], s=44, color="#C62828", alpha=0.9,
                   edgecolors="none", label="bipolar pitch routings")
        ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1.0)
        ax.set_xlabel("Sweep Test score $S_i$   (anchor 0.5)")
        ax.set_title(f"anchor {lab}:  Spearman $\\rho = {rho:.3f}$", fontsize=9.5)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel("Sweep Test score $S_i$   (shifted anchor)")
    axes[0].legend(fontsize=7.5, loc="lower right")
    sns.despine(fig=fig)
    save(fig, "ablation_anchor.png")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    log_path = runlog.start("08_paper_charts", tag="appendix")
    print(f"  Log file: {log_path}\n")
    chart_k_convergence()
    chart_concentration()
    chart_families()
    chart_conditioning()
    chart_anchors()
    print("\n  All appendix charts written.")


if __name__ == "__main__":
    main()
