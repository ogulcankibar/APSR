# -*- coding: utf-8 -*-
"""
06_gain_like_flags.py
---------------------
Automatic gain-family detection and a
parallel "timbre-only" ranking (post-processing on the exported Sobol audio
cache; ZERO re-rendering).

Rationale (paper Sections II-A and IV): loudness conditioning removes gain
effects, so a PURE-gain parameter can score highly only through its mute
transition — silence versus sound survives conditioning by design. Such a
parameter leaves a precise signature in the exported Sobol corpus:

    (i)  at least one of its K conditioned clips is silent, and
    (ii) the bulk of its NON-silent conditioned clips are (near-)identical
         (loudness normalisation has undone everything the parameter did).

Criterion (ii) is deliberately a FRACTION, not "all": clips rendered just
above the -70 LUFS gate are boosted by tens of dB during normalisation,
which amplifies the noise floor and makes the transition-zone clips differ
from the body of the range even for a textbook gain control; render noise
(FluidSynth) adds small differences on top.

For every analysed parameter this script reads the K cached WAVs and reports
    n_silent   : number of silent clips (peak < --silence-peak, default 1e-3
                 of full scale, i.e. about -60 dBFS)
    frac_close : fraction of non-silent clips whose relative RMS difference
                 to the reference clip (first non-silent in Sobol order,
                 i.e. the v=0.5 clip when v=0 is silent) is <= --close-tol
    spread_max : worst-case relative RMS difference (transparency)
and derives TWO flags:
    mute_transition = (n_silent >= 1)
        — the parameter reaches the silence-at-extreme confound documented
          in the paper; the timbre-only ranking excludes these.
    gain_like = mute_transition AND (frac_close >= --min-frac)
        — the STRICT pure-gain signature (conditioning undoes everything
          except the mute). Empirical finding: this fires on NO
          parameter of any backend — even FluidSynth's expression controller
          retains genuine level-coupled variation among its non-silent clips.
Bonus audit output: parameters whose clips are ALL bit-identical
(spread == 0, no silent clips) render the Sobol excitation inert —
e.g. FluidSynth gen.mod_sustain (128/128 identical), the audio-level proof
that its Sweep Test score is process render noise.

Outputs per synth:
    results_v2/<synth>/gain_like_flags.csv       (all parameters)
    results_v2/<synth>/timbre_only_ranking.csv   (mute-transition params
        excluded, S recomputed from the raw_* columns with min-max across
        the REMAINING parameters — the exact Eq.-2 procedure on the subset)

Usage:
    python 06_gain_like_flags.py                  # all backends, K128 cache
    python 06_gain_like_flags.py --synth fluidsynth
    python 06_gain_like_flags.py --cache-suffix _K128 --tol 1e-3
    python 06_gain_like_flags.py --synth fluidsynth --s-suffix _pr048 --cache-suffix _K128_pr048
        # second preset: reads perturbation_sensitivity_pr048.csv and
        # writes gain_like_flags_pr048_K128_pr048.csv etc.

Output names: any run other than the canonical one (--s-suffix '' and
--cache-suffix _K128) carries the suffix <s-suffix><cache-suffix>, so it
never overwrites the canonical files.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import conditioning as C
import runlog

RESULTS_ROOT = ROOT / "results_v2"

S_METRICS = ["rms", "log_stft", "log_mel", "mfcc", "centroid"]

_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
}

_PDIR_RE = re.compile(r"^p(\d+)_(.+)$")


def scan_parameter(pdir: Path, silence_peak: float,
                   close_tol: float) -> tuple[int, int, float, float]:
    """Return (n_clips, n_silent, frac_close, spread_max) for one parameter."""
    n_clips = n_silent = n_close = n_nonsilent = 0
    ref = None
    ref_rms = 0.0
    spread = 0.0
    for wav in sorted(pdir.glob("*.wav")):
        _, data = wavfile.read(str(wav), mmap=True)
        x = np.asarray(data, dtype=np.float32) / 32767.0
        n_clips += 1
        if float(np.abs(x).max()) < silence_peak:
            n_silent += 1
            continue
        n_nonsilent += 1
        if ref is None:
            ref = x
            ref_rms = float(np.sqrt(np.mean(ref ** 2)))
            n_close += 1
            continue
        d = float(np.sqrt(np.mean((x - ref) ** 2)))
        rel = d / ref_rms if ref_rms > 0 else np.inf
        spread = max(spread, rel)
        if rel <= close_tol:
            n_close += 1
    frac_close = n_close / n_nonsilent if n_nonsilent else 0.0
    return n_clips, n_silent, frac_close, spread


def load_sweep(synth: str, s_sfx: str = "") -> dict[str, dict[str, float]]:
    cols = ["S_i"] + [f"raw_{m}" for m in S_METRICS]
    out = {}
    with open(RESULTS_ROOT / synth / f"perturbation_sensitivity{s_sfx}.csv",
              newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["param_name"]] = {c: float(row[c]) for c in cols}
    return out


def minmax(col: np.ndarray) -> np.ndarray:
    rng = col.max() - col.min()
    return (col - col.min()) / rng if rng > 0 else np.zeros_like(col)


def out_suffix(s_sfx: str, cache_sfx: str) -> str:
    """'' for the canonical run (S canonical, K128 cache), else both suffixes."""
    if s_sfx == "" and cache_sfx == "_K128":
        return ""
    return s_sfx + cache_sfx


def analyse_synth(synth: str, cache_sfx: str, silence_peak: float,
                  close_tol: float, min_frac: float, s_sfx: str = "") -> None:
    cache = RESULTS_ROOT / synth / f"audio_cache{cache_sfx}"
    if not cache.is_dir():
        print(f"  [{_DISPLAY[synth]}] SKIPPED — no cache at {cache}")
        return
    s_path = RESULTS_ROOT / synth / f"perturbation_sensitivity{s_sfx}.csv"
    if not s_path.exists():
        print(f"  [{_DISPLAY[synth]}] SKIPPED — no Sweep Test file {s_path.name}")
        return
    osfx = out_suffix(s_sfx, cache_sfx)

    sweep = load_sweep(synth, s_sfx)
    s_rank = {}
    ordered = sorted(sweep, key=lambda n: -sweep[n]["S_i"])
    for r, n in enumerate(rankdata([-sweep[n]["S_i"] for n in ordered],
                                   method="average"), 0):
        s_rank[ordered[r]] = n

    t0 = time.time()
    rows = []
    for pdir in sorted(cache.iterdir()):
        m = _PDIR_RE.match(pdir.name)
        if not (pdir.is_dir() and m):
            continue
        name = m.group(2)
        if C.is_excluded(synth, name):     # not analysed
            continue
        n_clips, n_silent, frac_close, spread = scan_parameter(
            pdir, silence_peak, close_tol)
        mute_transition = n_silent >= 1
        gain_like = mute_transition and (frac_close >= min_frac)
        rows.append({"param_name": name, "n_clips": n_clips,
                     "n_silent": n_silent, "frac_close": frac_close,
                     "spread": spread, "mute_transition": mute_transition,
                     "gain_like": gain_like,
                     "S_i": sweep.get(name, {}).get("S_i", float("nan")),
                     "S_rank": s_rank.get(name, float("nan"))})

    print(f"\n{'=' * 70}")
    print(f"  {_DISPLAY[synth]}  ({len(rows)} parameters, "
          f"{sum(r['n_clips'] for r in rows)} clips scanned in "
          f"{time.time() - t0:.0f}s)")
    print(f"{'=' * 70}")
    with_silence = [r for r in rows if r["n_silent"] > 0]
    print(f"  Parameters with >=1 silent clip: {len(with_silence)}")
    print(f"  {'parameter':<22} {'n_silent':>8} {'frac_close':>10} "
          f"{'spread_max':>11} {'S_i':>7} {'S_rk':>5}  flag")
    for r in sorted(with_silence, key=lambda r: -r["frac_close"]):
        flag = ("GAIN-LIKE" if r["gain_like"] else
                "MUTE-TRANSITION" if r["mute_transition"] else "-")
        print(f"  {r['param_name']:<22} {r['n_silent']:>5}/{r['n_clips']:<3}"
              f" {r['frac_close']:>9.3f} {r['spread']:>11.3e}"
              f" {r['S_i']:>7.3f} {r['S_rank']:>5.0f}  {flag}")
    inert = [r for r in rows if r["n_silent"] == 0 and r["spread"] == 0.0
             and r["n_clips"] > 1]
    if inert:
        print(f"  Sobol-inert (ALL clips bit-identical): "
              + ", ".join(r["param_name"] for r in inert))

    # ── flags CSV ─────────────────────────────────────────────────────────────
    flags_path = RESULTS_ROOT / synth / f"gain_like_flags{osfx}.csv"
    with open(flags_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["param_name", "n_clips", "n_silent", "frac_close",
                    "spread_max", "mute_transition", "gain_like",
                    "S_i", "S_rank"])
        for r in sorted(rows, key=lambda r: -(r["S_i"] if np.isfinite(r["S_i"]) else -1)):
            w.writerow([r["param_name"], r["n_clips"], r["n_silent"],
                        f"{r['frac_close']:.4f}", f"{r['spread']:.6e}",
                        int(r["mute_transition"]), int(r["gain_like"]),
                        f"{r['S_i']:.6f}", f"{r['S_rank']:.1f}"])

    # ── timbre-only ranking (mute-transition excluded, Eq. 2 on the subset) ──
    flagged = {r["param_name"] for r in rows if r["mute_transition"]}
    keep    = [n for n in sweep if n not in flagged]
    raw     = {m: np.array([sweep[n][f"raw_{m}"] for n in keep])
               for m in S_METRICS}
    s_timbre = np.mean([minmax(raw[m]) for m in S_METRICS], axis=0)

    timbre_path = RESULTS_ROOT / synth / f"timbre_only_ranking{osfx}.csv"
    order = np.argsort(-s_timbre)
    with open(timbre_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "param_name", "S_timbre", "S_i_full", "S_rank_full"])
        for rank, i in enumerate(order, 1):
            n = keep[i]
            w.writerow([rank, n, f"{s_timbre[i]:.6f}",
                        f"{sweep[n]['S_i']:.6f}", f"{s_rank[n]:.1f}"])

    s_full_kept = np.array([sweep[n]["S_i"] for n in keep])
    rho = spearmanr(s_full_kept, s_timbre)[0] if len(keep) > 1 else float("nan")
    print(f"\n  Mute-transition excluded from timbre-only ranking: "
          f"{sorted(flagged) if flagged else 'none'}")
    print(f"  Timbre-only top-5 : "
          + " | ".join(f"{keep[i]}={s_timbre[i]:.3f}" for i in order[:5]))
    print(f"  rho(timbre-only, full restricted to kept) = {rho:+.4f}")
    print(f"  Flags  CSV -> {flags_path}")
    print(f"  Timbre CSV -> {timbre_path}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Gain-family detection from the Sobol audio cache "
                    "+ timbre-only ranking")
    ap.add_argument("--synth", default=None, choices=sorted(_DISPLAY),
                    help="Single backend (default: all with a cache)")
    ap.add_argument("--cache-suffix", default="_K128", metavar="SFX",
                    help="Audio cache to scan (default '_K128')")
    ap.add_argument("--s-suffix", default="", metavar="SFX",
                    help="Sweep Test file to read: perturbation_sensitivity<SFX>.csv"
                         " (default '' = canonical; second preset: '_pr048')")
    ap.add_argument("--silence-peak", type=float, default=1e-3, metavar="A",
                    help="Peak amplitude below which a clip is silent "
                         "(default 1e-3 of full scale, about -60 dBFS)")
    ap.add_argument("--close-tol", type=float, default=0.05, metavar="T",
                    help="Relative RMS difference below which a non-silent "
                         "clip counts as identical to the reference "
                         "(default 0.05; absorbs render noise)")
    ap.add_argument("--min-frac", type=float, default=0.8, metavar="F",
                    help="Min fraction of near-identical non-silent clips "
                         "for the gain-like flag (default 0.8)")
    args = ap.parse_args()

    log_path = runlog.start("06_gain_like_flags",
                            tag=(args.synth or "all") + args.s_suffix + args.cache_suffix)
    print(f"  Log file: {log_path}")
    print(f"  Sweep   : perturbation_sensitivity{args.s_suffix}.csv   "
          f"outputs suffixed '{out_suffix(args.s_suffix, args.cache_suffix)}'")
    print(f"  Cache   : audio_cache{args.cache_suffix}   "
          f"silence peak < {args.silence_peak:g}   "
          f"close tol {args.close_tol:g}   min frac {args.min_frac:g}")

    for s in ([args.synth] if args.synth else list(_DISPLAY)):
        analyse_synth(s, args.cache_suffix, args.silence_peak,
                      args.close_tol, args.min_frac, s_sfx=args.s_suffix)


if __name__ == "__main__":
    main()
