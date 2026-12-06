# -*- coding: utf-8 -*-
"""
07_ablation_compare.py
----------------------
Compare an ablation run against the
canonical run for one backend (pure post-processing; run AFTER the ablation
render finishes).

kind=sweep : compares S_i between
                 perturbation_sensitivity<base>.csv   (default base: '')
                 perturbation_sensitivity<suffix>.csv
kind=sobol : compares V_log_stft between
                 sobol_variance<base>.csv             (default base: '_K128')
                 sobol_variance<suffix>.csv

Reports Spearman rho and Kendall tau between the two rankings, the top-5 of
both runs side by side, and the ten largest rank movers (the parameters the
ablation promotes or demotes most) — without loudness normalisation these movers are expected to be
the gain-family parameters.

Output: results_v2/<synth>/ablation_compare_<kind><suffix>.csv
        (+ console tables)

Usage:
    python 07_ablation_compare.py --synth torchsynth --kind sweep --suffix _nocond
    python 07_ablation_compare.py --synth torchsynth --kind sweep --suffix _a25
    python 07_ablation_compare.py --synth torchsynth --kind sweep --suffix _G26
    python 07_ablation_compare.py --synth fluidsynth --kind sweep --suffix _fp3
    python 07_ablation_compare.py --synth torchsynth --kind sobol --suffix _K128_nocond
    python 07_ablation_compare.py --synth fluidsynth --kind sobol --suffix _K128_fp3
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
from param_display import pretty

RESULTS_ROOT = ROOT / "results_v2"

_KINDS = {
    # kind -> (file stem, score column, default base suffix)
    "sweep": ("perturbation_sensitivity", "S_i",        ""),
    "sobol": ("sobol_variance",           "V_log_stft", "_K128"),
}

_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
}


def load_scores(path: Path, col: str) -> dict[str, float]:
    if not path.exists():
        print(f"  ERROR: missing {path}")
        sys.exit(1)
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["param_name"]] = float(row[col])
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Compare an ablation run against the canonical run")
    ap.add_argument("--synth", required=True, choices=sorted(_DISPLAY))
    ap.add_argument("--kind", required=True, choices=sorted(_KINDS),
                    help="sweep: S_i files (01)   sobol: V files (02)")
    ap.add_argument("--suffix", required=True, metavar="SFX",
                    help="Suffix of the ablation run, e.g. '_nocond', '_a25',"
                         " '_G26', '_fp3', '_K128_nocond', '_K128_fp3'")
    ap.add_argument("--base", default=None, metavar="SFX",
                    help="Suffix of the reference run (default: '' for sweep,"
                         " '_K128' for sobol)")
    args = ap.parse_args()

    stem, col, base_default = _KINDS[args.kind]
    base = args.base if args.base is not None else base_default

    log_path = runlog.start("07_ablation_compare",
                            tag=f"{args.synth}_{args.kind}{args.suffix}")
    print(f"  Log file: {log_path}")

    a_path = RESULTS_ROOT / args.synth / f"{stem}{base}.csv"
    b_path = RESULTS_ROOT / args.synth / f"{stem}{args.suffix}.csv"
    A = load_scores(a_path, col)
    B = load_scores(b_path, col)

    names = sorted(set(A) & set(B))
    if len(names) != len(A) or len(names) != len(B):
        print(f"  WARNING: name mismatch — base:{len(A)} ablation:{len(B)} "
              f"aligned:{len(names)}")

    a = np.array([A[n] for n in names])
    b = np.array([B[n] for n in names])
    a_rank = rankdata(-a, method="average")
    b_rank = rankdata(-b, method="average")
    shift  = a_rank - b_rank          # positive: the ablation promotes it

    rho = spearmanr(a, b)[0]
    tau = kendalltau(a, b)[0]

    disp = _DISPLAY[args.synth]
    print(f"\n{'=' * 72}")
    print(f"  {disp} — {args.kind} ablation '{args.suffix}' vs base '{base or 'canonical'}'"
          f"  (n = {len(names)})")
    print(f"{'=' * 72}")
    print(f"  Spearman rho = {rho:+.4f}    Kendall tau = {tau:+.4f}")

    top_a = np.argsort(-a)[:5]
    top_b = np.argsort(-b)[:5]
    print(f"\n  {'#':>2}  {'base top-5':<34} {'ablation top-5':<34}")
    for r in range(5):
        ia, ib = top_a[r], top_b[r]
        print(f"  {r + 1:>2}  {pretty(names[ia]):<24} {a[ia]:>8.4g} "
              f" {pretty(names[ib]):<24} {b[ib]:>8.4g}")

    movers = np.argsort(-np.abs(shift))[:10]
    print(f"\n  Largest rank movers (ablation vs base):")
    print(f"  {'parameter':<28} {'base rk':>8} {'abl rk':>7} {'shift':>7}"
          f" {'base ' + col:>14} {'abl ' + col:>14}")
    for i in movers:
        print(f"  {pretty(names[i]):<28} {a_rank[i]:>8.1f} {b_rank[i]:>7.1f}"
              f" {shift[i]:>+7.1f} {a[i]:>14.5g} {b[i]:>14.5g}")

    out = RESULTS_ROOT / args.synth / f"ablation_compare_{args.kind}{args.suffix}.csv"
    order = np.argsort(-np.abs(shift))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["param_name", f"base_{col}", "base_rank",
                    f"ablation_{col}", "ablation_rank", "rank_shift",
                    "spearman_rho", "kendall_tau"])
        for i in order:
            w.writerow([names[i], f"{a[i]:.6g}", f"{a_rank[i]:.1f}",
                        f"{b[i]:.6g}", f"{b_rank[i]:.1f}", f"{shift[i]:+.1f}",
                        f"{rho:.6f}" if i == order[0] else "",
                        f"{tau:.6f}" if i == order[0] else ""])
    print(f"\n  Comparison CSV -> {out}")


if __name__ == "__main__":
    main()
