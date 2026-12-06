# -*- coding: utf-8 -*-
"""
13_window_reanalysis.py
-----------------------
Window re-analysis: does the release tail drive the Variance Test ranking?

Post-processing only: ZERO rendering. For every analysed parameter the K
cached Variance Test clips (results_v2/<synth>/audio_cache_K128/, the
exported -23 LUFS clips, 16-bit PCM) are read back, and the five variance
maps of metrics.variance_maps() are computed twice:

  full   : on the whole 3.0 s clip, as 02_sobol_variance.py does. The
           16-bit cache stands in for the float clips that 02 analysed,
           and it does not reproduce them exactly: 02 exported with
           int16 truncation, so tail samples below one LSB (about
           -90 dBFS) became exact zeros. The log-STFT and centroid sums
           react to those near-silent cells (spot check,
           TorchSynth vco2.tuning: log-STFT -5 %, centroid +38 %, RMS
           envelope 5e-5). The windowed scores are therefore compared with
           full-window scores from the SAME cache, and the rank agreement
           between those and the canonical scores is reported.
  window : on the segment [t0, t1) only. The default 0.10-1.00 s is the
           note-on part after the first 100 ms and before note-off at
           1.0 s. The segment is re-normalised to -23 LUFS on its own
           (conditioning.normalise_lufs; a segment below the -70 LUFS gate
           passes unmodified, as everywhere else in the pipeline), so a
           control that only lengthens the tail cannot change the level of
           the note-on part. --no-renorm keeps the clip-level gain instead.

Per parameter and map: per-cell variance across the K clips (ddof = 1),
summed over all cells, the raw V of the paper's Eq. 3. No render-noise
floor is subtracted, because the baseline renders that define the floor
are not cached. The floor is exactly zero on the four deterministic
backends. On FluidSynth both the windowed and the full-window scores
from the cache are therefore raw, and they are compared with each other.

Reported per backend (console and summary CSV):
  rho(V_full_cache, V_canonical)        fidelity of the cache substitution
  rho(V_window, V_full_cache)           the main answer: how much the ranking
                                        changes when the tail is removed
  rho(S, V_canonical), rho(S, V_full_cache), rho(S, V_window)
  rho(S, V_agg) for the full and windowed five-map aggregate
                                        (03_correlation_validation's V_agg)
  top-5 by V_full_cache and by V_window, and how many they share.

Outputs (canonical files are never touched):
  results_v2/<synth>/sobol_variance<cache><win>.csv
      e.g. sobol_variance_K128_win010_100.csv, with the canonical columns
      (V_* = rawV_*, floor not applied), so that
        python 03_correlation_validation.py --v-suffix _K128_win010_100
        python 07_ablation_compare.py --synth <s> --kind sobol --suffix _K128_win010_100 --base _K128_cachefull
      work unchanged
  results_v2/<synth>/sobol_variance<cache>_cachefull.csv
      the full-window scores recomputed from the cache (same columns;
      identical on every run, because it depends on the cache only)
  results_v2/window_reanalysis<cache><win>.csv      per-backend summary

Usage:
    python 13_window_reanalysis.py                     # all backends, 0.10-1.00 s
    python 13_window_reanalysis.py --synth torchsynth
    python 13_window_reanalysis.py --window 1.0 3.0    # tail only -> _win100_300
    python 13_window_reanalysis.py --no-renorm         # -> _win010_100_norenorm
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
from scipy.stats import spearmanr

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import conditioning as C
import metrics as M
import runlog
from param_display import pretty

RESULTS_ROOT = ROOT / "results_v2"

V_NAMES  = M.VARIANCE_MAP_NAMES          # ["log_stft","log_mel","mfcc","rms_env","centroid"]
HEADLINE = "log_stft"                    # V_i ranking map, as in 02 and 03

_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
}

_PDIR_RE = re.compile(r"^p(\d+)_(.+)$")
_LUFS_MIN_SEC = 0.4                      # one BS.1770 gating block


def _safe_name(name: str) -> str:
    """Folder-name form of a parameter name (identical to 02's _safe_name)."""
    return re.sub(r"[^\w.\-]", "_", name)


# ── Streaming per-cell variance ──────────────────────────────────────────────

class CellVariance:
    """Per-cell sample variance (ddof = 1) accumulated one map at a time.
    Shifted by the first map for numerical stability; equals
    np.stack(maps).var(axis=0, ddof=1) without holding K maps in memory."""

    def __init__(self) -> None:
        self.n = 0
        self.shift = self.s1 = self.s2 = None

    def add(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if self.n == 0:
            self.shift = x.copy()
            self.s1 = np.zeros_like(x)
            self.s2 = np.zeros_like(x)
        d = x - self.shift
        self.s1 += d
        self.s2 += d * d
        self.n += 1

    def summed(self) -> float:
        if self.n < 2:
            return 0.0
        var = (self.s2 - self.s1 * self.s1 / self.n) / (self.n - 1)
        return float(np.clip(var, 0.0, None).sum())


# ── I/O ──────────────────────────────────────────────────────────────────────

def read_clip(path: Path) -> np.ndarray:
    """One cached clip as float64 in [-1, 1] (02 exported int16 * 32767)."""
    sr, data = wavfile.read(str(path))
    if sr != C.SAMPLE_RATE:
        raise ValueError(f"{path.name}: sample rate {sr}, expected {C.SAMPLE_RATE}")
    if data.dtype != np.int16 or data.ndim != 1:
        raise ValueError(f"{path.name}: expected mono int16, got {data.dtype} "
                         f"with shape {data.shape}")
    if len(data) != C.N_AUDIO:
        raise ValueError(f"{path.name}: {len(data)} samples, expected {C.N_AUDIO}")
    return data.astype(np.float64) / 32767.0


def load_table(path: Path, cols: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["param_name"]] = {c: float(row[c]) for c in cols}
    return out


def save_v_csv(path: Path, scores: dict[str, dict[str, float]]) -> None:
    """Write scores with the canonical sobol_variance columns. V_* = rawV_*
    because no floor is subtracted here (see the module docstring)."""
    names = sorted(scores, key=lambda n: (-scores[n][HEADLINE], n))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "param_name"]
                   + [f"V_{v}" for v in V_NAMES]
                   + [f"rawV_{v}" for v in V_NAMES])
        for rank, n in enumerate(names, 1):
            w.writerow([rank, n]
                       + [f"{scores[n][v]:.6g}" for v in V_NAMES]
                       + [f"{scores[n][v]:.6g}" for v in V_NAMES])


# ── Statistics ───────────────────────────────────────────────────────────────

def rho(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def aggregate_v(table: dict[str, dict[str, float]], names: list[str]) -> np.ndarray:
    """Five-map aggregate of 03_correlation_validation: each map min-max
    normalised across parameters, then averaged."""
    agg = np.zeros(len(names))
    for v in V_NAMES:
        col = np.array([table[n][v] for n in names])
        rng = col.max() - col.min()
        if rng > 0:
            agg += (col - col.min()) / rng
    return agg / len(V_NAMES)


def top_k(names: list[str], vals: np.ndarray, k: int = 5) -> list[str]:
    order = sorted(range(len(names)), key=lambda i: (-vals[i], names[i]))
    return [names[i] for i in order[:k]]


# ── Per-parameter analysis ───────────────────────────────────────────────────

def analyse_parameter(pdir: Path, i0: int, i1: int, renorm: bool
                      ) -> tuple[dict[str, float], dict[str, float], int, int]:
    """Return (full-window raw V, windowed raw V, n_clips, n_silent_segments)
    for one parameter folder of the cache."""
    full = {v: CellVariance() for v in V_NAMES}
    win  = {v: CellVariance() for v in V_NAMES}
    wavs = sorted(pdir.glob("sobol*_v*.wav"))
    n_silent = 0
    for path in wavs:
        x = read_clip(path)
        maps = M.variance_maps(x)
        for v in V_NAMES:
            full[v].add(maps[v])

        seg = x[i0:i1]
        if renorm:
            seg = C.normalise_lufs(seg)
        if float(np.abs(seg).max()) < 1e-3:          # about -60 dBFS, as in 06
            n_silent += 1
        maps = M.variance_maps(seg)
        for v in V_NAMES:
            win[v].add(maps[v])
    return ({v: full[v].summed() for v in V_NAMES},
            {v: win[v].summed() for v in V_NAMES},
            len(wavs), n_silent)


# ── Per-backend analysis ─────────────────────────────────────────────────────

def analyse_synth(synth: str, cache_sfx: str, win_sfx: str, i0: int, i1: int,
                  renorm: bool) -> dict | None:
    disp   = _DISPLAY[synth]
    cache  = RESULTS_ROOT / synth / f"audio_cache{cache_sfx}"
    s_path = RESULTS_ROOT / synth / "perturbation_sensitivity.csv"
    v_path = RESULTS_ROOT / synth / f"sobol_variance{cache_sfx}.csv"
    missing = [p for p in (cache, s_path, v_path) if not p.exists()]
    if missing:
        print(f"\n  [{disp}] SKIPPED — missing: " + ", ".join(str(p) for p in missing))
        return None

    S     = {n: r["S_i"] for n, r in load_table(s_path, ["S_i"]).items()}
    Vcan  = load_table(v_path, [f"V_{v}" for v in V_NAMES])
    Vcan  = {n: {v: r[f"V_{v}"] for v in V_NAMES} for n, r in Vcan.items()}

    by_folder = {_safe_name(n): n for n in Vcan}
    if len(by_folder) != len(Vcan):
        print(f"\n  [{disp}] ERROR: two parameter names share one folder name.")
        return None

    folders, extra = [], []
    for pdir in sorted(cache.iterdir()):
        m = _PDIR_RE.match(pdir.name)
        if not (pdir.is_dir() and m):
            continue
        name = by_folder.get(m.group(2))
        if name is None:
            extra.append(pdir.name)
        else:
            folders.append((name, pdir))
    absent = sorted(set(Vcan) - {n for n, _ in folders})
    if absent:
        print(f"\n  [{disp}] ERROR: no cache folder for {len(absent)} analysed "
              f"parameter(s): {', '.join(absent)}")
        return None

    print(f"\n{'=' * 72}")
    print(f"  {disp}: {len(folders)} parameters from {cache}")
    print(f"{'=' * 72}")
    if extra:
        print(f"  Not in the canonical CSV, skipped: {', '.join(extra)}")
    if synth == "fluidsynth":
        print("  NOTE: no render-noise floor is subtracted here (the baseline renders"
              "\n        are not cached); canonical FluidSynth V subtracts it.")

    full, win = {}, {}
    k_counts, silent_total = set(), 0
    t0 = time.time()
    for j, (name, pdir) in enumerate(folders, 1):
        t_p = time.time()
        full[name], win[name], n_clips, n_sil = analyse_parameter(pdir, i0, i1, renorm)
        k_counts.add(n_clips)
        silent_total += n_sil
        eta = (time.time() - t0) / j * (len(folders) - j)
        print(f"  [{j:>3d}/{len(folders)}]  {name:<30} K={n_clips:<4d}"
              f" V_full={full[name][HEADLINE]:>11.5g}  V_win={win[name][HEADLINE]:>11.5g}"
              f"  {time.time() - t_p:4.1f}s  ETA {int(eta // 60)}m{int(eta % 60):02d}s")
    if len(k_counts) != 1:
        print(f"  WARNING: parameters have different clip counts: {sorted(k_counts)}")

    out_win  = RESULTS_ROOT / synth / f"sobol_variance{cache_sfx}{win_sfx}.csv"
    out_full = RESULTS_ROOT / synth / f"sobol_variance{cache_sfx}_cachefull.csv"
    save_v_csv(out_win, win)
    save_v_csv(out_full, full)

    # ── Rank statistics on the parameters present in all three lists ─────────
    names = sorted(set(S) & set(full))
    if len(names) != len(full):
        print(f"  WARNING: {len(full) - len(names)} parameter(s) have no Sweep Test score.")
    s      = np.array([S[n] for n in names])
    v_can  = np.array([Vcan[n][HEADLINE] for n in names])
    v_full = np.array([full[n][HEADLINE] for n in names])
    v_win  = np.array([win[n][HEADLINE] for n in names])
    a_full = aggregate_v(full, names)
    a_win  = aggregate_v(win, names)

    top_full = top_k(names, v_full)
    top_win  = top_k(names, v_win)
    res = {
        "synth": synth, "n": len(names), "k": min(k_counts),
        "silent_segments": silent_total,
        "rho_fullcache_vs_canonical": rho(v_full, v_can),
        "rho_window_vs_fullcache":    rho(v_win, v_full),
        "rho_window_vs_canonical":    rho(v_win, v_can),
        "rho_agg_window_vs_fullcache": rho(a_win, a_full),
        "rho_S_canonical": rho(s, v_can),
        "rho_S_fullcache": rho(s, v_full),
        "rho_S_window":    rho(s, v_win),
        "rho_S_agg_fullcache": rho(s, a_full),
        "rho_S_agg_window":    rho(s, a_win),
        "top5_overlap": len(set(top_full) & set(top_win)),
        "top5_fullcache": top_full,
        "top5_window":    top_win,
    }

    print(f"\n  Clips read: {len(folders)} x {min(k_counts)}   "
          f"segments below about -60 dBFS: {silent_total}")
    print(f"  rho(V_full_cache, V_canonical) = {res['rho_fullcache_vs_canonical']:+.4f}"
          f"   (cache fidelity)")
    print(f"  rho(V_window, V_full_cache)    = {res['rho_window_vs_fullcache']:+.4f}"
          f"   (five-map aggregate: {res['rho_agg_window_vs_fullcache']:+.4f})")
    print(f"  rho(S, V): canonical {res['rho_S_canonical']:+.4f}   full cache "
          f"{res['rho_S_fullcache']:+.4f}   window {res['rho_S_window']:+.4f}")
    print(f"  rho(S, V_agg): full cache {res['rho_S_agg_fullcache']:+.4f}   "
          f"window {res['rho_S_agg_window']:+.4f}")
    print(f"\n  {'#':>2}  {'top-5, full clip (cache)':<34} {'top-5, window':<34}")
    for r in range(min(5, len(names))):
        print(f"  {r + 1:>2}  {pretty(top_full[r]):<34} {pretty(top_win[r]):<34}")
    print(f"  Shared by both top-5 lists: {res['top5_overlap']} of 5")
    print(f"  Window CSV -> {out_win}")
    print(f"  Full   CSV -> {out_full}")
    return res


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Variance Test re-computed on a time window of the "
                    "cached clips (no rendering)")
    ap.add_argument("--synth", default=None, choices=sorted(_DISPLAY),
                    help="Single backend (default: every backend with a cache)")
    ap.add_argument("--cache-suffix", default="_K128", metavar="SFX",
                    help="Audio cache and canonical V file to use (default '_K128')")
    ap.add_argument("--window", nargs=2, type=float, default=[0.10, 1.00],
                    metavar=("T0", "T1"),
                    help="Segment start and end in seconds (default 0.10 1.00)")
    ap.add_argument("--no-renorm", action="store_true",
                    help="Do not re-normalise the segment to -23 LUFS "
                         "(adds '_norenorm' to the output names)")
    args = ap.parse_args()

    t_start, t_end = args.window
    renorm = not args.no_renorm
    i0, i1 = round(t_start * C.SAMPLE_RATE), round(t_end * C.SAMPLE_RATE)
    if not (0 <= i0 < i1 <= C.N_AUDIO):
        sys.exit(f"  ERROR: window {t_start}-{t_end} s is outside the "
                 f"{C.CLIP_SEC} s clip.")
    if i1 - i0 < M.N_FFT:
        sys.exit(f"  ERROR: window shorter than one {M.N_FFT}-sample frame.")
    if renorm and (t_end - t_start) < _LUFS_MIN_SEC:
        sys.exit(f"  ERROR: loudness re-normalisation needs at least "
                 f"{_LUFS_MIN_SEC} s; use a longer window or --no-renorm.")
    win_sfx = (f"_win{round(t_start * 100):03d}_{round(t_end * 100):03d}"
               + ("" if renorm else "_norenorm"))

    log_path = runlog.start("13_window_reanalysis",
                            tag=(args.synth or "all") + args.cache_suffix + win_sfx)
    n_frames = 1 + (i1 - i0 - M.N_FFT) // M.HOP
    print(f"  Log file : {log_path}")
    print(f"  Loudness : {C.NORM_METHOD}")
    if renorm and not C.NORM_METHOD.startswith("EBU"):
        sys.exit("  ERROR: pyloudnorm is not available in this interpreter, so the "
                 "segments would be RMS-normalised instead of -23 LUFS. Use the "
                 "environment of the 01/02 runs, or pass --no-renorm.")
    print(f"  Cache    : audio_cache{args.cache_suffix}  (no rendering)")
    print(f"  Window   : {t_start:.2f}-{t_end:.2f} s = samples {i0}-{i1} "
          f"({n_frames} STFT frames; full clip 559)")
    print(f"  Segment  : " + (f"re-normalised to {C.LUFS_TARGET:.0f} LUFS "
                              f"(gate {C.SILENCE_GATE_LUFS:.0f} LUFS)" if renorm
                              else "clip-level gain kept (--no-renorm)"))
    print(f"  Suffix   : {args.cache_suffix}{win_sfx}")

    synths = [args.synth] if args.synth else list(_DISPLAY)
    summary = [r for s in synths
               if (r := analyse_synth(s, args.cache_suffix, win_sfx, i0, i1,
                                      renorm)) is not None]
    if not summary:
        return

    out = RESULTS_ROOT / f"window_reanalysis{args.cache_suffix}{win_sfx}.csv"
    cols = ["synth", "n", "k", "silent_segments",
            "rho_fullcache_vs_canonical", "rho_window_vs_fullcache",
            "rho_window_vs_canonical", "rho_agg_window_vs_fullcache",
            "rho_S_canonical", "rho_S_fullcache", "rho_S_window",
            "rho_S_agg_fullcache", "rho_S_agg_window",
            "top5_overlap", "top5_fullcache", "top5_window"]
    # Merge with an existing summary: rows of the backends analysed now are
    # replaced, rows of the others are kept (a single-backend re-run, e.g.
    # FluidSynth after its repair, must not drop the other four rows).
    merged: dict[str, list[str]] = {}
    if out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                merged[row["synth"]] = [row.get(c, "") for c in cols]
        kept = sorted(set(merged) - {r["synth"] for r in summary})
        if kept:
            print(f"  Summary CSV: keeping the existing rows of {', '.join(kept)}")
    for r in summary:
        merged[r["synth"]] = [f"{r[c]:.6f}" if isinstance(r[c], float)
                              else "|".join(r[c]) if isinstance(r[c], list)
                              else str(r[c]) for c in cols]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in sorted(merged, key=lambda s: list(_DISPLAY).index(s)
                        if s in _DISPLAY else len(_DISPLAY)):
            w.writerow(merged[s])

    print(f"\n{'=' * 72}")
    print(f"  Summary, window {t_start:.2f}-{t_end:.2f} s "
          f"({'re-normalised' if renorm else 'no re-normalisation'})")
    print(f"{'=' * 72}")
    print(f"  {'backend':<11} {'n':>3} {'fidelity':>9} {'win/full':>9} "
          f"{'S/V full':>9} {'S/V win':>8} {'top-5':>6}")
    for r in summary:
        print(f"  {_DISPLAY[r['synth']]:<11} {r['n']:>3} "
              f"{r['rho_fullcache_vs_canonical']:>+9.4f} "
              f"{r['rho_window_vs_fullcache']:>+9.4f} "
              f"{r['rho_S_fullcache']:>+9.4f} {r['rho_S_window']:>+8.4f} "
              f"{r['top5_overlap']:>4d}/5")
    print(f"\n  Summary CSV -> {out}")


if __name__ == "__main__":
    main()
