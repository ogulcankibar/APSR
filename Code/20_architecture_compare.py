# -*- coding: utf-8 -*-
"""
20_architecture_compare.py
--------------------------
Architecture comparison: compare the rankings of three
synthesis architectures in ONE framework (Pedalboard): the canonical
subtractive patch ("pedalboard") and the FM and additive patches
("pedalboard_fm", "pedalboard_add"), which share 28 controls (amplifier
envelope, LFO 1, delay, chorus, reverb, distortion, master) and differ only in
the sound source. Post-processing: reads the 01/02/03 outputs, renders nothing.

Reports, per patch: N, rho(S,V) and rho(S,V_agg) (from 03), the top 5 of each
test, the inert controls and the 90 % concentration point; for the 28 shared
controls: their ranks in each patch and the pairwise Spearman rho of those
ranks between architectures (Sweep and Variance Test); for the source blocks:
where their controls rank in their own patch.

Input : results_v2/<patch>/perturbation_sensitivity.csv, sobol_variance_K128.csv,
        validation_pairs_K128.csv; validation_summary_K128.csv (pedalboard) and
        validation_summary_K128_<patch>.csv (FM and additive patches)
Output: results_v2/architecture_compare.csv          (one row per control and patch)
        results_v2/architecture_compare_summary.csv  (pairwise rho of the shared ranks)

Usage:
    python 20_architecture_compare.py
"""

from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import runlog
from param_display import pretty
from synths.pedalboard_arch_synth import SHARED_NAMES

R = ROOT / "results_v2"
PATCHES = {"pedalboard": "subtractive", "pedalboard_fm": "FM", "pedalboard_add": "additive"}
ZERO = 1e-12


def load(patch: str):
    def read(path, key):
        with open(path, newline="", encoding="utf-8") as f:
            return {r["param_name"]: float(r[key]) for r in csv.DictReader(f)}
    S = read(R / patch / "perturbation_sensitivity.csv", "S_i")
    V = read(R / patch / "sobol_variance_K128.csv", "V_log_stft")
    summ = R / ("validation_summary_K128.csv" if patch == "pedalboard"
                else f"validation_summary_K128_{patch}.csv")
    with open(summ, newline="", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["synth"] == patch)
    return S, V, float(row["spearman_rho"]), float(row["spearman_rho_agg"])


def ranks(d: dict[str, float], names: list[str]) -> dict[str, float]:
    x = np.array([d[n] for n in names])
    order = (-x).argsort().argsort().astype(float) + 1.0
    # average ranks for ties
    out = {}
    for v in np.unique(x):
        idx = np.where(x == v)[0]
        for i in idx:
            out[names[i]] = float(np.mean(order[idx]))
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    log_path = runlog.start("20_architecture_compare", tag="E6")
    print(f"  Log file: {log_path}")

    data = {p: load(p) for p in PATCHES}
    rows = []
    for p, (S, V, rho, rho_agg) in data.items():
        names = sorted(S)
        missing = [n for n in SHARED_NAMES if n not in S]
        if missing:
            sys.exit(f"  {p}: shared controls missing from the results: {missing}")
        rS, rV = ranks(S, names), ranks(V, names)
        sS = sorted(S.values(), reverse=True)
        cum = np.cumsum(sS) / sum(sS)
        k90 = int(np.searchsorted(cum, 0.9) + 1)
        inert = sorted(n for n in names if S[n] <= 0 and V[n] <= ZERO * max(V.values()))
        print(f"\n  {PATCHES[p]} ({p}): N = {len(names)}, rho(S,V) = {rho:+.3f}, "
              f"rho(S,V_agg) = {rho_agg:+.3f}, 90 % of S at {k90} of {len(names)}, "
              f"inert {len(inert)}{': ' + ', '.join(inert) if inert else ''}")
        print("    top 5 S: " + "; ".join(f"{pretty(n)} {S[n]:.2f}"
                                          for n in sorted(names, key=lambda n: -S[n])[:5]))
        print("    top 5 V: " + "; ".join(pretty(n) for n in sorted(names, key=lambda n: -V[n])[:5]))
        src = [n for n in names if n not in SHARED_NAMES]
        print(f"    source block ({len(src)}): " + "; ".join(
            f"{pretty(n)} {rS[n]:g}/{rV[n]:g}" for n in sorted(src, key=lambda n: rS[n])))
        for n in names:
            rows.append({"patch": p, "architecture": PATCHES[p], "parameter": n,
                         "label": pretty(n), "block": "shared" if n in SHARED_NAMES else "source",
                         "S_i": f"{S[n]:.6f}", "S_rank": rS[n], "V_log_stft": f"{V[n]:.6g}",
                         "V_rank": rV[n]})

    # shared controls: ranks among the 28 shared controls, pairwise agreement
    shared_r = {p: (ranks(data[p][0], SHARED_NAMES), ranks(data[p][1], SHARED_NAMES))
                for p in PATCHES}
    summary = []
    print("\n  Shared controls (28): agreement of their ranks between architectures")
    for a, b in itertools.combinations(PATCHES, 2):
        for k, lab in ((0, "Sweep"), (1, "Variance")):
            xa = [shared_r[a][k][n] for n in SHARED_NAMES]
            xb = [shared_r[b][k][n] for n in SHARED_NAMES]
            rho = spearmanr(xa, xb)[0]
            tau = kendalltau(xa, xb)[0]
            summary.append({"pair": f"{PATCHES[a]} vs {PATCHES[b]}", "test": lab,
                            "spearman_rho": f"{rho:.6f}", "kendall_tau": f"{tau:.6f}"})
            print(f"    {PATCHES[a]:>11} vs {PATCHES[b]:<9} {lab:<8} rho = {rho:+.3f}  tau = {tau:+.3f}")
    print("\n  Shared controls: Sweep Test rank among the 28 (subtractive / FM / additive)")
    order = sorted(SHARED_NAMES, key=lambda n: shared_r["pedalboard"][0][n])
    for n in order:
        r = [shared_r[p][0][n] for p in PATCHES]
        print(f"    {pretty(n):<28} {r[0]:5.1f} {r[1]:5.1f} {r[2]:5.1f}   spread {max(r) - min(r):4.1f}")

    out = R / "architecture_compare.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out2 = R / "architecture_compare_summary.csv"
    with open(out2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\n  CSV -> {out}\n  CSV -> {out2}")


if __name__ == "__main__":
    main()
