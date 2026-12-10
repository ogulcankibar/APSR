# -*- coding: utf-8 -*-
"""
05_review_ablations.py
----------------------
Robustness ablations (pure post-processing,
ZERO re-rendering; reads only the existing result CSVs).

Leave-one-out descriptor ablation
    For each of the five descriptors m, rebuild the scores WITHOUT metric m:
      S^(-m)     = mean of the other four nm_* columns (Sweep Test side)
      V_agg^(-m) = mean of the other four cross-parameter min-max normalised
                   V_* columns (Variance Test side)
    and report, per backend and per left-out metric:
      rho(S, S^(-m))          — stability of the Sweep Test ranking
      rho(V_agg, V_agg^(-m))  — stability of the Variance Test aggregate ranking
      rho(S^(-m), V_agg^(-m)) — does the agreement survive the ablation?
    High minima across m  ->  no single descriptor dominates any ranking.

Normalisation robustness
    Rebuild S from the gate-filtered raw_* columns with two alternative
    scalings and compare each against the min-max S_i of Eq. (2):
      percentile: (x - P5) / (P95 - P5), clipped to [0, 1], mean of five
      rank      : column ranks rescaled to [0, 1], mean of five
    Reported as Spearman rho and Kendall tau per backend. High values ->
    the ranking is not an artefact of min-max scaling (e.g., of mode
    switches saturating the scale).

Input : results_v2/<synth>/perturbation_sensitivity.csv
        results_v2/<synth>/sobol_variance_K128.csv
Output: results_v2/ablation_leave_one_out.csv
        results_v2/ablation_normalisation.csv
        (+ console tables)

Usage:
    python 05_review_ablations.py
    python 05_review_ablations.py --v-suffix _K64   # ablate another Sobol run
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import runlog

RESULTS_ROOT = ROOT / "results_v2"

# (label, Sweep-side column stem, Sobol-side column stem) — the temporal-energy
# descriptor is called "rms" in the Sweep CSV and "rms_env" in the Sobol CSV.
PAIRS = [("log_stft", "log_stft", "log_stft"),
         ("log_mel",  "log_mel",  "log_mel"),
         ("mfcc",     "mfcc",     "mfcc"),
         ("rms",      "rms",      "rms_env"),
         ("centroid", "centroid", "centroid")]
METRICS = [p[0] for p in PAIRS]
S_COL   = {p[0]: p[1] for p in PAIRS}
V_COL   = {p[0]: p[2] for p in PAIRS}

_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
}


def load_table(path: Path, cols: list[str]) -> dict[str, dict[str, float]]:
    table = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["param_name"]] = {c: float(row[c]) for c in cols}
    return table


def minmax(col: np.ndarray) -> np.ndarray:
    rng = col.max() - col.min()
    return (col - col.min()) / rng if rng > 0 else np.zeros_like(col)


def pctl(col: np.ndarray, lo: float = 5.0, hi: float = 95.0) -> np.ndarray:
    p_lo, p_hi = np.percentile(col, [lo, hi])
    if p_hi <= p_lo:
        return np.zeros_like(col)
    return np.clip((col - p_lo) / (p_hi - p_lo), 0.0, 1.0)


def rankscale(col: np.ndarray) -> np.ndarray:
    n = len(col)
    return (rankdata(col, method="average") - 1.0) / (n - 1.0) if n > 1 else col * 0.0


def ablate_synth(synth: str, vsfx: str) -> tuple[list[dict], dict] | None:
    s_path = RESULTS_ROOT / synth / "perturbation_sensitivity.csv"
    v_path = RESULTS_ROOT / synth / f"sobol_variance{vsfx}.csv"
    if not s_path.exists() or not v_path.exists():
        missing = [p.name for p in (s_path, v_path) if not p.exists()]
        print(f"  [{_DISPLAY[synth]}] SKIPPED — missing: {', '.join(missing)}")
        return None

    s_cols = ["S_i"] + [f"nm_{S_COL[m]}" for m in METRICS] + [f"raw_{S_COL[m]}" for m in METRICS]
    Stab = load_table(s_path, s_cols)
    Vtab = load_table(v_path, [f"V_{V_COL[m]}" for m in METRICS])

    names = sorted(set(Stab) & set(Vtab))
    n = len(names)

    s_full = np.array([Stab[p]["S_i"] for p in names])
    nm     = {m: np.array([Stab[p][f"nm_{S_COL[m]}"]  for p in names]) for m in METRICS}
    raw    = {m: np.array([Stab[p][f"raw_{S_COL[m]}"] for p in names]) for m in METRICS}
    v_norm = {m: minmax(np.array([Vtab[p][f"V_{V_COL[m]}"] for p in names])) for m in METRICS}
    v_full = np.mean([v_norm[m] for m in METRICS], axis=0)

    # sanity: S_i must equal the mean of the nm_* columns
    s_check = np.mean([nm[m] for m in METRICS], axis=0)
    drift = float(np.abs(s_check - s_full).max())
    if drift > 1e-4:
        print(f"  [{_DISPLAY[synth]}] WARNING: S_i vs mean(nm_*) drift {drift:.2e}")

    # ── Leave-one-out ─────────────────────────────────────────────────────────
    loo_rows = []
    print(f"\n{'=' * 70}")
    print(f"  {_DISPLAY[synth]}  (n = {n})")
    print(f"{'=' * 70}")
    print(f"  Leave-one-out          rho(S,S-)   rho(V,V-)   rho(S-,V-)")
    for m in METRICS:
        others  = [x for x in METRICS if x != m]
        s_loo   = np.mean([nm[x] for x in others], axis=0)
        v_loo   = np.mean([v_norm[x] for x in others], axis=0)
        r_s     = spearmanr(s_full, s_loo)[0]
        r_v     = spearmanr(v_full, v_loo)[0]
        r_cross = spearmanr(s_loo, v_loo)[0]
        loo_rows.append({"synth": synth, "left_out": m, "rho_S_loo": r_s,
                         "rho_Vagg_loo": r_v, "rho_cross_loo": r_cross})
        print(f"    - {m:<18} {r_s:>+9.4f} {r_v:>+11.4f} {r_cross:>+11.4f}")
    worst = {
        "rho_S_loo":     min(r["rho_S_loo"] for r in loo_rows),
        "rho_Vagg_loo":  min(r["rho_Vagg_loo"] for r in loo_rows),
        "rho_cross_loo": min(r["rho_cross_loo"] for r in loo_rows),
    }
    print(f"    {'WORST CASE':<20} {worst['rho_S_loo']:>+9.4f} "
          f"{worst['rho_Vagg_loo']:>+11.4f} {worst['rho_cross_loo']:>+11.4f}")

    # ── Normalisation robustness ─────────────────────────────────────────────
    s_pctl = np.mean([pctl(raw[m])      for m in METRICS], axis=0)
    s_rank = np.mean([rankscale(raw[m]) for m in METRICS], axis=0)
    rho_p, tau_p = spearmanr(s_full, s_pctl)[0], kendalltau(s_full, s_pctl)[0]
    rho_r, tau_r = spearmanr(s_full, s_rank)[0], kendalltau(s_full, s_rank)[0]
    print(f"  Normalisation          rho         tau")
    print(f"    percentile (5-95)  {rho_p:>+9.4f} {tau_p:>+11.4f}")
    print(f"    rank scaling       {rho_r:>+9.4f} {tau_r:>+11.4f}")

    norm_row = {"synth": synth, "n": n,
                "rho_pctl": rho_p, "tau_pctl": tau_p,
                "rho_rank": rho_r, "tau_rank": tau_r, **worst}
    return loo_rows, norm_row


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Robustness ablations: leave-one-out + normalisation robustness")
    ap.add_argument("--synth", default=None, choices=sorted(_DISPLAY),
                    help="Single backend (default: all found)")
    ap.add_argument("--v-suffix", default="_K128", metavar="SFX",
                    help="Sobol run to ablate (default '_K128')")
    args = ap.parse_args()

    log_path = runlog.start("05_review_ablations",
                            tag=(args.synth or "all") + args.v_suffix)
    print(f"  Log file: {log_path}")
    print(f"  V source: sobol_variance{args.v_suffix}.csv")

    synths = [args.synth] if args.synth else list(_DISPLAY)
    all_loo, all_norm = [], []
    for s in synths:
        res = ablate_synth(s, args.v_suffix)
        if res is not None:
            loo_rows, norm_row = res
            all_loo.extend(loo_rows)
            all_norm.append(norm_row)

    if not all_norm:
        print("  Nothing to ablate.")
        return

    loo_out = RESULTS_ROOT / "ablation_leave_one_out.csv"
    with open(loo_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["synth", "left_out", "rho_S_loo", "rho_Vagg_loo", "rho_cross_loo"])
        for r in all_loo:
            w.writerow([r["synth"], r["left_out"], f"{r['rho_S_loo']:.6f}",
                        f"{r['rho_Vagg_loo']:.6f}", f"{r['rho_cross_loo']:.6f}"])

    norm_out = RESULTS_ROOT / "ablation_normalisation.csv"
    with open(norm_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["synth", "n", "worst_rho_S_loo", "worst_rho_Vagg_loo",
                    "worst_rho_cross_loo", "rho_pctl", "tau_pctl",
                    "rho_rank", "tau_rank"])
        for r in all_norm:
            w.writerow([r["synth"], r["n"], f"{r['rho_S_loo']:.6f}",
                        f"{r['rho_Vagg_loo']:.6f}", f"{r['rho_cross_loo']:.6f}",
                        f"{r['rho_pctl']:.6f}", f"{r['tau_pctl']:.6f}",
                        f"{r['rho_rank']:.6f}", f"{r['tau_rank']:.6f}"])

    print(f"\n{'=' * 70}")
    print("  SUMMARY  (worst-case leave-one-out | normalisation alternatives)")
    print(f"{'=' * 70}")
    print(f"  {'backend':<12} {'S-loo':>8} {'V-loo':>8} {'X-loo':>8}"
          f" {'rho_pctl':>9} {'rho_rank':>9}")
    for r in all_norm:
        print(f"  {r['synth']:<12} {r['rho_S_loo']:>+8.3f} {r['rho_Vagg_loo']:>+8.3f}"
              f" {r['rho_cross_loo']:>+8.3f} {r['rho_pctl']:>+9.3f} {r['rho_rank']:>+9.3f}")
    print(f"\n  Leave-one-out CSV -> {loo_out}")
    print(f"  Normalisation CSV -> {norm_out}")


if __name__ == "__main__":
    main()
