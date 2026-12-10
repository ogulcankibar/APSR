# -*- coding: utf-8 -*-
"""
03_correlation_validation.py
----------------------------
Agreement between the two scores, as a rank correlation.

For each backend, loads the two per-parameter score lists:
    S list — local sweep sensitivity S_i      (01_perturbation_sensitivity.py)
    V list — Sobol output variance V_i        (02_sobol_variance.py,
                                               headline log-STFT map)
aligns them by parameter name and computes the Spearman rank correlation
rho(S, V). High rho = the two scores order the parameters alike. Both tests
move one parameter over a uniform grid around the same anchor, so this is a
check of internal consistency, not an independent validation of the ranking.

Metric symmetry: S_i aggregates five
descriptors while the headline V uses only the log-STFT map. This script
therefore ALSO builds the fully symmetric aggregate
    V_agg = mean over the five V columns, each min-max normalised ACROSS
            parameters (mirroring the S_i aggregation of Eq. 2)
and reports rho(S, V_agg) next to the headline rho(S, V_log_stft) in the
console, the pairs CSVs, and the summary CSV.

Also reports the strongest DISAGREEMENTS (parameters ranked high by one
test and low by the other) — these are the cases worth manual listening
inspection, not necessarily errors.

Input : results_v2/<synth>/perturbation_sensitivity.csv
        results_v2/<synth>/sobol_variance_K<K>.csv
Output: results_v2/validation_summary_K<K>.csv          (rho per backend)
        results_v2/<synth>/validation_pairs_K<K>.csv    (aligned S,V + ranks)
        ../figures/<synth>_rank_agreement_K<K>.png      (rank slope chart)
The K suffix defaults to _K128 (the canonical Sobol run); pass --v-suffix
to compare with another K. No rendering — pure post-processing.

Usage:
    python 03_correlation_validation.py            # all backends, K=128 run
    python 03_correlation_validation.py --synth pyo
    python 03_correlation_validation.py --v-suffix _K64
        # compares S_i with the K=64 Variance Test side run
        # (sobol_variance_K64.csv) -> *_K64 outputs
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import conditioning as C
import runlog

RESULTS_ROOT = ROOT / "results_v2"
FIG_DIR      = ROOT.parent / "figures"

HEADLINE_V = "V_log_stft"
V_COLUMNS  = ["V_log_stft", "V_log_mel", "V_mfcc", "V_rms_env", "V_centroid"]

_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
    # FM and additive sources in the Pedalboard frame (architecture comparison).
    # Validated only when named with --synth; their summary goes to its own file.
    "pedalboard_fm":  "Pedalboard FM",
    "pedalboard_add": "Pedalboard additive",
}
CANONICAL = ["torchsynth", "pyo", "pedalboard", "csound", "fluidsynth"]
E6 = ["pedalboard_fm", "pedalboard_add"]


def load_scores(path: Path, col: str) -> dict[str, float]:
    scores = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            scores[row["param_name"]] = float(row[col])
    return scores


def load_v_table(path: Path) -> dict[str, dict[str, float]]:
    """All five V columns per parameter."""
    table = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["param_name"]] = {c: float(row[c]) for c in V_COLUMNS}
    return table


def aggregate_v(table: dict[str, dict[str, float]], names: list[str]) -> np.ndarray:
    """Symmetric five-map aggregate: min-max normalise each V column across
    the parameters, then average — the exact mirror of the S_i aggregation."""
    agg = np.zeros(len(names))
    for c in V_COLUMNS:
        col = np.array([table[n][c] for n in names])
        rng = col.max() - col.min()
        if rng > 0:
            agg += (col - col.min()) / rng
    return agg / len(V_COLUMNS)


def plot_rank_agreement(names: list[str], s_rank: np.ndarray,
                        v_rank: np.ndarray, movers: list[int],
                        fig_path: Path) -> Path:
    """Rank slope chart: one line per parameter from its Sweep Test rank to
    its Variance Test rank.

    Why ranks: an S-vs-V scatter stays hard to
    read even after density colouring, because the variance axis spans ~30
    decades and most parameters collapse into one corner of the frame.
    Spearman's rho is a statement about RANKS, so the ranks are plotted
    directly. A horizontal line means the two tests place that
    parameter identically, and the overall flatness of the bundle is the
    visual form of rho. No log axis, no overplotting of identical values.

    Drawn at the final JAES print width of one supplementary panel (82 mm,
    text >= 8 pt). The disagreements are dashed as
    well as red so that they stay distinct from the leaders in greyscale.

    Layout: the parameter names do not sit beside the plot, where they would
    take over half of the 82 mm panel and squeeze the slope into a narrow
    strip. The slope spans the panel between two labelled rank axes (Sweep Test on
    the left, Variance Test on the right). Each disagreement carries a number
    on its own line, and a key below the plot names it with its two ranks.
    Line colours and styles are explained in the LaTeX caption, so the
    image has no legend."""
    import figure_style as FS
    from param_display import pretty

    FS.apply()
    W_MM, H_MM = FS.WIDTH_MM["single"], 100.0
    L_MM, R_MM, T_MM, B_MM = 13.0, 13.0, 4.0, 28.0     # axes margins, mm
    fig = plt.figure(figsize=FS.size("single", H_MM))
    ax = fig.add_axes([L_MM / W_MM, B_MM / H_MM,
                       (W_MM - L_MM - R_MM) / W_MM, (H_MM - T_MM - B_MM) / H_MM])
    ax_w_mm, ax_h_mm = W_MM - L_MM - R_MM, H_MM - T_MM - B_MM

    n_par   = len(names)
    leaders = [int(i) for i in np.argsort(s_rank)[:5]]        # Sweep Test top-5
    special = set(movers) | set(leaders)
    LEAD, MOVE, REST, INK = "#1565C0", "#C62828", "#B0BEC5", "#212121"
    DASH = (0, (3, 1.5))

    for i in range(n_par):
        if i not in special:
            ax.plot([0, 1], [s_rank[i], v_rank[i]], color=REST, lw=0.6,
                    alpha=0.8, zorder=1, solid_capstyle="round")
    # A leader that is also a disagreement (FluidSynth's render-noise
    # artefact) is drawn once, as a disagreement: a blue line under red
    # dashes would read as a third line style.
    for i in leaders:
        if i in movers:
            continue
        ax.plot([0, 1], [s_rank[i], v_rank[i]], color=LEAD, lw=1.5,
                zorder=3, solid_capstyle="round", clip_on=False)
    for i in movers:
        ax.plot([0, 1], [s_rank[i], v_rank[i]], color=MOVE, lw=1.5,
                ls=DASH, zorder=4, clip_on=False)
    for i in special:
        ax.scatter([0, 1], [s_rank[i], v_rank[i]], s=12, zorder=5,
                   color=MOVE if i in movers else LEAD,
                   marker="s" if i in movers else "o", clip_on=False)

    # Bound the axis by the ranks that actually occur: with tied blocks the
    # largest average rank is well below N, and padding to N leaves an empty
    # strip at the bottom of the frame.
    r_max = float(max(s_rank.max(), v_rank.max()))
    y_bot, y_top, x_lo, x_hi = r_max + 2.0, -0.5, -0.04, 1.04

    # Disagreements that share both ranks (tied pairs are common) draw one
    # line, so they share one number. Numbers follow the size of the rank
    # gap: 1 = largest disagreement.
    groups: dict[tuple[float, float], list[int]] = {}
    for i in movers:
        groups.setdefault((round(float(s_rank[i]), 3),
                           round(float(v_rank[i]), 3)), []).append(i)
    order = sorted(groups, key=lambda k: -abs(k[0] - k[1]))

    def to_mm(t: float, y: float) -> tuple[float, float]:
        return ((t - x_lo) / (x_hi - x_lo) * ax_w_mm,
                (y - y_top) / (y_bot - y_top) * ax_h_mm)

    # Place each number on its own line where it collides least: at least
    # 5 mm from the numbers already placed and 2.2 mm from the other
    # disagreement lines, trying the middle of the line first.
    badge = dict(boxstyle="circle,pad=0.18", fc="white", ec=MOVE, lw=0.8)
    placed: list[tuple[float, float]] = []
    for k, key in enumerate(order, 1):
        s0, v0 = key
        best, best_score = None, -1.0
        for t in (0.5, 0.35, 0.65, 0.22, 0.78, 0.12, 0.88):
            y = s0 + t * (v0 - s0)
            px, py = to_mm(t, y)
            d_lab = min((np.hypot(px - qx, py - qy) for qx, qy in placed),
                        default=99.0)
            d_line = min((abs(py - to_mm(t, o[0] + t * (o[1] - o[0]))[1])
                          for o in order if o != key), default=99.0)
            score = min(d_lab / 5.0, d_line / 2.2)
            if score >= 1.0:
                best = (t, y)
                break
            if score > best_score:
                best, best_score = (t, y), score
        placed.append(to_mm(*best))
        ax.text(best[0], best[1], str(k), ha="center", va="center",
                fontsize=FS.MIN_PT, color=MOVE, fontweight="bold",
                bbox=badge, zorder=7)

        grp   = groups[key]
        label = pretty(names[grp[0]])
        if len(grp) > 1:
            label += f" (+{len(grp) - 1} tied)"
        y_key = (B_MM - 6.0 - 4.2 * (k - 1)) / H_MM       # key rows, top down
        fig.text(4.0 / W_MM, y_key, str(k), ha="center", va="center",
                 fontsize=FS.MIN_PT, color=MOVE, fontweight="bold", bbox=badge)
        fig.text(7.5 / W_MM, y_key, f"{label}   {s0:g} → {v0:g}",
                 ha="left", va="center", fontsize=FS.MIN_PT, color=INK)

    # No tied-block callout: explanatory sentences belong in the LaTeX
    # caption, not inside the image. The size of the tied block is reported
    # in the console summary and in validation_pairs*.csv.
    ticks = [1] + list(range(10, int(r_max) + 1, 10))
    ax.set_ylim(y_bot, y_top)                      # rank 1 at the top
    ax.set_xlim(x_lo, x_hi)
    ax.set_xticks([])
    ax.set_yticks(ticks)
    ax.set_ylabel("Sweep Test rank")
    ax.grid(True, axis="y", alpha=0.25)
    ax.grid(False, axis="x")
    for side in ("top", "bottom"):
        ax.spines[side].set_visible(False)

    # Right-hand axis: the same rank scale, read for the Variance Test.
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(ticks)
    ax2.set_ylabel("Variance Test rank")
    ax2.grid(False)
    for side in ("top", "bottom"):
        ax2.spines[side].set_visible(False)

    # No figure title: the LaTeX caption carries the backend name, rho, the
    # aggregate rho, n and the p-value.
    return FS.save(fig, fig_path, "single")


def validate_synth(synth: str, vsfx: str = "", ssfx: str = "") -> dict | None:
    out_sfx = ssfx + vsfx        # output tag combines both input suffixes
    s_path = RESULTS_ROOT / synth / f"perturbation_sensitivity{ssfx}.csv"
    v_path = RESULTS_ROOT / synth / f"sobol_variance{vsfx}.csv"
    if not s_path.exists() or not v_path.exists():
        missing = [p.name for p in (s_path, v_path) if not p.exists()]
        print(f"  [{_DISPLAY[synth]}] SKIPPED — missing: {', '.join(missing)}")
        return None

    S    = load_scores(s_path, "S_i")
    Vtab = load_v_table(v_path)

    # Parameters that are not analysed (pinned or not connected)
    # must already be absent: S_i is min-max normalised in 01 across the
    # parameters present, so a stale file cannot be repaired here.
    stale = sorted(n for n in set(S) | set(Vtab) if C.is_excluded(synth, n))
    if stale:
        print(f"  [{_DISPLAY[synth]}] ERROR: {s_path.name} / {v_path.name} still hold "
              f"not-analysed parameters {stale}.\n"
              f"  Re-finalise them first: 01_perturbation_sensitivity.py and "
              f"02_sobol_variance.py --refinalize (same flags as the run).")
        sys.exit(1)

    names = sorted(set(S) & set(Vtab))
    if len(names) != len(S) or len(names) != len(Vtab):
        print(f"  [{_DISPLAY[synth]}] WARNING: name mismatch — "
              f"S:{len(S)} V:{len(Vtab)} aligned:{len(names)}")

    s_vals = np.array([S[n] for n in names])
    v_vals = np.array([Vtab[n][HEADLINE_V] for n in names])
    v_agg  = aggregate_v(Vtab, names)

    rho, p         = spearmanr(s_vals, v_vals)
    rho_agg, p_agg = spearmanr(s_vals, v_agg)

    # Ranks (1 = most sensitive / most variance)
    s_rank = rankdata(-s_vals, method="average")
    v_rank = rankdata(-v_vals, method="average")
    a_rank = rankdata(-v_agg,  method="average")
    gap    = s_rank - v_rank            # positive: V ranks it higher than S

    # The five largest disagreements, defined once: highlighted in the figure
    # and listed in the console report.
    movers = [int(i) for i in np.argsort(-np.abs(gap))[:5]]

    # ── Per-synth pair CSV ─────────────────────────────────────────────────────
    pairs_path = RESULTS_ROOT / synth / f"validation_pairs{out_sfx}.csv"
    order = np.argsort(-s_vals)
    with open(pairs_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["param_name", "S_i", "S_rank", HEADLINE_V, "V_rank", "rank_gap",
                    "V_agg", "V_agg_rank"])
        for i in order:
            w.writerow([names[i], f"{s_vals[i]:.6f}", f"{s_rank[i]:.1f}",
                        f"{v_vals[i]:.6g}", f"{v_rank[i]:.1f}", f"{gap[i]:+.1f}",
                        f"{v_agg[i]:.6f}", f"{a_rank[i]:.1f}"])

    # ── Rank-agreement figure ──────────────────────────────────────────────────
    fig_path = FIG_DIR / f"{synth}_rank_agreement{out_sfx}.png"
    plot_rank_agreement(names, s_rank, v_rank, movers, fig_path)

    # ── Console report ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 66}")
    print(f"  {_DISPLAY[synth]}  (n = {len(names)} parameters)")
    print(f"{'=' * 66}")
    print(f"  Spearman rho(S, V_log_stft) = {rho:+.4f}   p = {p:.3e}")
    print(f"  Spearman rho(S, V_agg)      = {rho_agg:+.4f}   p = {p_agg:.3e}"
          f"   (symmetric five-map aggregate)")
    print(f"\n  Top-10 by S_i (with V rank):")
    print(f"  {'#':>3}  {'parameter':<26} {'S_i':>8}  {'S_rk':>5} {'V_rk':>5} {'gap':>6}")
    for i in order[:10]:
        print(f"  {int(s_rank[i]):>3}  {names[i]:<26} {s_vals[i]:>8.4f}  "
              f"{s_rank[i]:>5.1f} {v_rank[i]:>5.1f} {gap[i]:>+6.1f}")
    print(f"\n  Strongest disagreements (|rank gap|):")
    for i in movers:
        direction = "S high / V low" if gap[i] < 0 else "V high / S low"
        print(f"    {names[i]:<26} S_rk={s_rank[i]:.0f}  V_rk={v_rank[i]:.0f}  "
              f"({direction})")
    print(f"  Pairs CSV -> {pairs_path}")
    print(f"  Figure    -> {fig_path}")

    return {"synth": synth, "n": len(names), "rho": rho, "p": p,
            "rho_agg": rho_agg, "p_agg": p_agg}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Spearman rank correlation between the S_i and V_i lists")
    ap.add_argument("--synth", default=None, choices=sorted(_DISPLAY),
                    help="Single backend (default: all with both CSVs present)")
    ap.add_argument("--v-suffix", default="_K128", metavar="SFX",
                    help="K suffix of the Variance Test run to compare with:\n"
                         "reads sobol_variance<SFX>.csv and writes matching\n"
                         "suffixed pairs/scatter/summary outputs.\n"
                         "Default '_K128' (the canonical run); use '_K64'\n"
                         "for the convergence side run.")
    ap.add_argument("--s-suffix", default="", metavar="SFX",
                    help="Suffix of the Sweep Test run to compare (e.g. '_fp3'\n"
                         "for the pooled-floor ablation): reads\n"
                         "perturbation_sensitivity<SFX>.csv. Default: the\n"
                         "canonical unsuffixed file. Output names carry\n"
                         "both suffixes.")
    args = ap.parse_args()

    log_path = runlog.start("03_correlation_validation",
                            tag=(args.synth or "all") + (args.s_suffix or "")
                                + (args.v_suffix or ""))
    print(f"  Log file: {log_path}")
    print(f"  S source: perturbation_sensitivity{args.s_suffix}.csv")
    print(f"  V source: sobol_variance{args.v_suffix}.csv")
    print()

    synths = [args.synth] if args.synth else list(CANONICAL)
    summary = [r for s in synths
               if (r := validate_synth(s, args.v_suffix, args.s_suffix)) is not None]

    if summary:
        fields = ["synth", "n_params", "spearman_rho", "p_value",
                  "spearman_rho_agg", "p_value_agg"]
        rows = [{"synth": r["synth"], "n_params": r["n"], "spearman_rho": f"{r['rho']:.6f}",
                 "p_value": f"{r['p']:.6e}", "spearman_rho_agg": f"{r['rho_agg']:.6f}",
                 "p_value_agg": f"{r['p_agg']:.6e}"} for r in summary]
        if args.synth in E6:
            # The FM and additive patches never enter the canonical summary
            out = RESULTS_ROOT / f"validation_summary{args.s_suffix}{args.v_suffix}_{args.synth}.csv"
        else:
            out = RESULTS_ROOT / f"validation_summary{args.s_suffix}{args.v_suffix}.csv"
            if args.synth and out.exists():
                # A single-backend run updates its own row and keeps the others
                with open(out, newline="", encoding="utf-8") as f:
                    old = [r for r in csv.DictReader(f) if r["synth"] != args.synth]
                order = {s: i for i, s in enumerate(_DISPLAY)}
                rows = sorted(old + rows, key=lambda r: order.get(r["synth"], 99))
                print(f"  (kept the other rows of {out.name})")
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\n{'=' * 66}")
        print("  Agreement per backend  (headline | five-map aggregate)")
        print(f"{'=' * 66}")
        for r in summary:
            verdict = ("STRONG" if r["rho"] >= 0.7 else
                       "MODERATE" if r["rho"] >= 0.4 else "WEAK")
            print(f"  {_DISPLAY[r['synth']]:<12} rho = {r['rho']:+.4f}  "
                  f"rho_agg = {r['rho_agg']:+.4f}  "
                  f"(p = {r['p']:.2e}, n = {r['n']})  [{verdict}]")
        print(f"\n  Summary -> {out}")


if __name__ == "__main__":
    main()
