# -*- coding: utf-8 -*-
"""
14_fluidsynth_repeat_check.py
-----------------------------
FluidSynth repeatability check: are renders that should be identical really
identical, within a process and from process to process? The check runs
FluidSynth with its file audio driver started (unless --no-driver is given)
and without the generator offsets, so the modulation-envelope generators it
sweeps cannot change the sound, and any deviation in their sweep is render
noise. In the reported runs the offsets are applied, and the hold and decay
of that envelope do change the sound.

What this script does: it repeats the Sweep Test of these controls with the
procedure of 01_perturbation_sensitivity.py (fresh worker process;
one discarded warm-up render; baseline pairs for the noise floor; a
101-step sweep rendered one clip at a time; the in-sweep clip at p = 0.5
as reference; the five deviations of metrics.deviations on loudness-
normalised clips), in N independent processes, and records every render:

  * a hash of the raw render, so identical renders can be counted;
  * peak, RMS, integrated loudness, onset and end of the sound, render time;
  * the five deviations against the sweep's reference clip;
  * whether the render differs from the most common render of its group
    ("abnormal": for an inert control every sweep step should be
    identical, so any other render is a rendering fault).

Per process it also renders the baseline vector repeatedly, to count how
often an unchanged parameter vector renders differently. Abnormal clips are
written as 32-bit float WAV files for listening.

Reading the result:
  * every render of a group identical (raw means 0) -> this configuration
    renders without noise;
  * abnormal renders in some processes -> their rate, size and audio show
    what the fault looks like (silent, truncated, shifted, noisy);
  * a deviation that recurs for one control and not for the others -> the
    control itself changes the sound.
  The sweeps run in the wrapper's parameter order, but without the
  parameters that precede them in a full Sweep Test (--params adds more).

Outputs (results_v2/fluidsynth/, every name carries the suffix _repeat<N>):
  repeat_check_renders_repeat<N>.csv   one row per render
  repeat_check_summary_repeat<N>.csv   one row per process x control, plus
                                       one floor row per process
  repeat_check_repeat<N>/              WAVs of abnormal renders (+ the
                                       modal render of each group)

Usage (FluidSynth runs need the SoundFont, as for 01):
    python 14_fluidsynth_repeat_check.py --sf2 /path/to/sf_GMbank.sf2
    python 14_fluidsynth_repeat_check.py --sf2 ... --processes 10
    python 14_fluidsynth_repeat_check.py --sf2 ... --params gen.mod_hold gen.mod_decay gen.mod_sustain gen.vol_sustain
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import conditioning as C
import metrics as M
import runlog

RESULTS = ROOT / "results_v2" / "fluidsynth"
G = 101                                  # sweep steps, as in 01
ANCHOR = 0.5
GATE_K = 3.0                             # 01's render-noise gate factor
DEFAULT_PARAMS = ["gen.mod_hold", "gen.mod_decay", "gen.mod_sustain"]
ABNORMAL_PEAK = 1e-3                     # "sound present" threshold for onset/end

# Context from earlier processes (01 worker logs; raw mean log-STFT deviation)
EARLIER = {
    "gen.mod_hold":    [("2026-07-08", 0.0), ("2026-07-13 canonical", 3.705), ("2026-07-21 _fp3", 2.793)],
    "gen.mod_decay":   [("2026-07-08", 0.0), ("2026-07-13 canonical", 0.0),   ("2026-07-21 _fp3", 0.0)],
    "gen.mod_sustain": [("2026-07-08", 0.0), ("2026-07-13 canonical", 2099.0), ("2026-07-21 _fp3", 0.0)],
}

RENDER_COLS = ["process", "attempt", "kind", "param", "step", "value", "is_ref",
               "t_s", "render_ms", "hash", "peak", "rms", "lufs", "onset_ms",
               "end_ms"] + [f"dev_{m}" for m in M.METRIC_NAMES] + [
               "dev_modal_log_stft", "abnormal"]


# ── FluidSynth C-library log silencer and stderr fallback (as in 01/02) ──────

_LOG_SILENCED = False
_FD_SUPPRESS = False   # FluidSynth only (an fd-2 redirect kills other backends, WinError 6)


def silence_fluidsynth_c_logging() -> bool:
    global _LOG_SILENCED
    import ctypes
    from ctypes.util import find_library
    dll = None
    for name in ("libfluidsynth-3", "fluidsynth-3", "libfluidsynth-2",
                 "fluidsynth-2", "libfluidsynth", "fluidsynth"):
        path = find_library(name)
        if path:
            try:
                dll = ctypes.CDLL(path)
                break
            except OSError:
                continue
    if dll is None or not hasattr(dll, "fluid_set_log_function"):
        return False
    dll.fluid_set_log_function.restype = ctypes.c_void_p
    dll.fluid_set_log_function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    for level in (1, 2, 3, 4):
        dll.fluid_set_log_function(level, None, None)
    _LOG_SILENCED = True
    return True


@contextlib.contextmanager
def suppress_c_stderr():
    if not _FD_SUPPRESS or _LOG_SILENCED:
        yield
        return
    sys.stderr.flush()
    saved_fd = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved_fd, 2)
        os.close(devnull)
        os.close(saved_fd)


def make_fluidsynth(sf2: str | None, start_driver: bool = True):
    from synths import FluidSynth
    if sf2:
        os.environ["FLUIDSYNTH_SF2"] = sf2
    # The check uses the configuration with the file audio driver, without
    # generator offsets and with the legacy pitch-bend mapping (+2 st at the
    # anchor), set explicitly because the wrapper defaults differ.
    return FluidSynth(midi_file=C.MIDI_FILE, sample_rate=C.SAMPLE_RATE,
                      duration_sec=C.CLIP_SEC, start_audio_driver=start_driver,
                      apply_generators=False, legacy_pitch_bend=True)


# ── Per-render diagnostics ───────────────────────────────────────────────────

def diagnostics(x: np.ndarray) -> dict:
    a = np.abs(x)
    loud = np.flatnonzero(a > ABNORMAL_PEAK)
    try:
        lufs = float(C._METER.integrated_loudness(x.astype(np.float64)[:, None]))
    except Exception:
        lufs = float("nan")
    return {
        "hash": hashlib.md5(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()[:12],
        "peak": float(a.max()),
        "rms": float(np.sqrt(np.mean(x.astype(np.float64) ** 2))),
        "lufs": lufs,
        "onset_ms": float(loud[0] / C.SAMPLE_RATE * 1000) if loud.size else float("nan"),
        "end_ms": float(loud[-1] / C.SAMPLE_RATE * 1000) if loud.size else float("nan"),
    }


def fmt(v) -> str:
    if isinstance(v, float):
        return "" if np.isnan(v) else f"{v:.6g}"
    return str(v)


# ── Worker: one independent process ──────────────────────────────────────────

def run_worker(args) -> int:
    global _FD_SUPPRESS
    k, att = args.process_id, args.attempt
    log_path = runlog.start("14_fluidsynth_repeat_check",
                            tag=f"{args.suffix}_proc{k}_try{att}")
    print(f"  Log file     : {log_path}")
    print(f"  Normalisation: {C.NORM_METHOD}")
    if not C.NORM_METHOD.startswith("EBU"):
        print("  ERROR: pyloudnorm is not available in this interpreter, so the clips "
              "would not be normalised as in the canonical run. Use the environment "
              "of the 01/02 runs.")
        return 3

    synth = make_fluidsynth(args.sf2, start_driver=not args.no_driver)
    print(f"  Audio driver : {'NOT started (offline get_samples only)' if args.no_driver else 'started (file audio driver)'}")
    # preset selected and read back as render() does (raises if absent)
    print(f"  FluidSynth   : {synth.describe()}")
    quiet = silence_fluidsynth_c_logging()
    if not quiet:
        _FD_SUPPRESS = True
    names = synth.parameter_names
    active = set(C.active_parameter_indices(synth))
    targets = []
    for p in args.params:
        if p not in names:
            print(f"  ERROR: unknown parameter '{p}'")
            return 2
        if names.index(p) not in active:
            print(f"  ERROR: '{p}' is pinned and not analysed")
            return 2
        targets.append(names.index(p))
    targets.sort()                                   # canonical order
    baseline = C.baseline_vector(synth, ANCHOR)
    wav_dir = RESULTS / f"repeat_check{args.suffix}"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Process {k} (attempt {att}); C-library log "
          f"{'silenced' if quiet else 'fd-redirect fallback'}")
    print(f"  Controls     : {', '.join(names[i] for i in targets)}")

    t_proc = time.time()
    rows: list[dict] = []

    def render(vec: np.ndarray) -> tuple[np.ndarray, float, float]:
        t0 = time.time()
        with suppress_c_stderr():
            x = np.asarray(synth.render(vec), dtype=np.float32)
        return x, time.time() - t_proc, (time.time() - t0) * 1000

    def base_row(kind, param, step, value, is_ref, x, t_s, ms) -> dict:
        r = {"process": k, "attempt": att, "kind": kind, "param": param,
             "step": step, "value": value, "is_ref": int(is_ref),
             "t_s": t_s, "render_ms": ms}
        r.update(diagnostics(x))
        for m in M.METRIC_NAMES:
            r[f"dev_{m}"] = float("nan")
        r["dev_modal_log_stft"] = float("nan")
        r["abnormal"] = 0
        return r

    # ── Baseline group: warm-up, floor pairs, repeats ────────────────────────
    base_clips: list[np.ndarray] = []
    x, t_s, ms = render(baseline)
    rows.append(base_row("warmup", "baseline", 0, ANCHOR, 0, x, t_s, ms))
    base_clips.append(x)
    for pr in range(args.floor_pairs):
        xa, ta, ma = render(baseline)
        xb, tb, mb = render(baseline)
        dev = M.deviations(M.features(C.condition_clip(xb)), M.features(C.condition_clip(xa)))
        ra = base_row("floor_a", "baseline", pr, ANCHOR, 0, xa, ta, ma)
        rb = base_row("floor_b", "baseline", pr, ANCHOR, 0, xb, tb, mb)
        for m in M.METRIC_NAMES:
            rb[f"dev_{m}"] = dev[m]
        rows += [ra, rb]
        base_clips += [xa, xb]
    for rp in range(args.baseline_repeats):
        x, t_s, ms = render(baseline)
        rows.append(base_row("repeat", "baseline", rp, ANCHOR, 0, x, t_s, ms))
        base_clips.append(x)
    mark_abnormal(rows, base_clips, "baseline", wav_dir, k, args.save_max)
    floor_rows = [r for r in rows if r["kind"] == "floor_b"]
    print("  Floor pairs (log-STFT): "
          + ", ".join(f"{r['dev_log_stft']:.4g}" for r in floor_rows)
          + f";  baseline renders distinct: "
            f"{len({r['hash'] for r in rows if r['param'] == 'baseline'})}"
            f" of {len(base_clips)}")

    # ── Sweeps ────────────────────────────────────────────────────────────────
    sweep_vals = np.linspace(0.0, 1.0, G, dtype=np.float32)
    ref_idx = int(np.argmin(np.abs(sweep_vals.astype(np.float64) - ANCHOR)))
    for i in targets:
        name = names[i]
        t_p = time.time()
        clips, prow = [], []
        for g in range(G):
            vec = baseline.copy()
            vec[i] = sweep_vals[g]
            x, t_s, ms = render(vec)
            clips.append(x)
            prow.append(base_row("sweep", name, g, float(sweep_vals[g]),
                                 g == ref_idx, x, t_s, ms))
        f_ref = M.features(C.condition_clip(clips[ref_idx]))
        for g in range(G):
            if g == ref_idx:
                continue
            dev = M.deviations(M.features(C.condition_clip(clips[g])), f_ref)
            for m in M.METRIC_NAMES:
                prow[g][f"dev_{m}"] = dev[m]
        mark_abnormal(prow, clips, name, wav_dir, k, args.save_max)
        rows += prow
        raw = np.mean([[r[f"dev_{m}"] for m in M.METRIC_NAMES]
                       for r in prow if not r["is_ref"]], axis=0)
        n_ab = sum(r["abnormal"] for r in prow)
        print(f"  {name:<18} raw log-STFT mean {raw[1]:>10.4g}   distinct renders "
              f"{len({r['hash'] for r in prow}):>3}   abnormal {n_ab:>3}"
              f"   reference abnormal: {'yes' if prow[ref_idx]['abnormal'] else 'no'}"
              f"   {time.time() - t_p:5.1f}s")

    out = RESULTS / f"repeat_check_renders{args.suffix}_proc{k}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(RENDER_COLS)
        for r in rows:
            w.writerow([fmt(r[c]) for c in RENDER_COLS])
    print(f"  Process {k} done: {len(rows)} renders in {time.time() - t_proc:.0f}s -> {out}")
    return 0


def mark_abnormal(rows: list[dict], clips: list[np.ndarray], group: str,
                  wav_dir: Path, k: int, save_max: int) -> None:
    """Flag renders whose hash differs from the group's most common hash,
    add their log-STFT distance to the modal render, save WAVs."""
    modal_hash, _ = Counter(r["hash"] for r in rows).most_common(1)[0]
    modal = clips[[r["hash"] for r in rows].index(modal_hash)]
    f_modal = M.features(C.condition_clip(modal))
    saved = 0
    safe = group.replace(".", "_")
    for r, x in zip(rows, clips):
        if r["hash"] == modal_hash:
            r["dev_modal_log_stft"] = 0.0
            continue
        r["abnormal"] = 1
        r["dev_modal_log_stft"] = M.deviations(
            M.features(C.condition_clip(x)), f_modal)["log_stft"]
        if saved < save_max:
            wavfile.write(str(wav_dir / f"proc{k}_{safe}_{r['kind']}{r['step']:03d}_{r['hash']}.wav"),
                          C.SAMPLE_RATE, x.astype(np.float32))
            saved += 1
    if saved:
        wavfile.write(str(wav_dir / f"proc{k}_{safe}_MODAL_{modal_hash}.wav"),
                      C.SAMPLE_RATE, modal.astype(np.float32))


# ── Supervisor: N fresh processes, then the summary ─────────────────────────

def run_supervisor(args) -> int:
    log_path = runlog.start("14_fluidsynth_repeat_check", tag=args.suffix)
    print(f"  Log file     : {log_path}")
    print(f"  Normalisation: {C.NORM_METHOD}")
    if not C.NORM_METHOD.startswith("EBU"):
        print("  ERROR: pyloudnorm is not available in this interpreter. Use the "
              "environment of the 01/02 runs.")
        return 3
    n_per = 1 + 2 * args.floor_pairs + args.baseline_repeats + G * len(args.params)
    print(f"  Processes    : {args.processes} x {n_per} renders "
          f"(warm-up, {args.floor_pairs} floor pairs, {args.baseline_repeats} "
          f"baseline repeats, {len(args.params)} sweeps of {G})")
    print(f"  Controls     : {', '.join(args.params)}")

    attempts = {}
    for k in range(1, args.processes + 1):
        part = RESULTS / f"repeat_check_renders{args.suffix}_proc{k}.csv"
        for att in range(1, args.max_attempts + 1):
            if part.exists():
                part.unlink()
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--process-id", str(k), "--attempt", str(att),
                   "--suffix", args.suffix, "--floor-pairs", str(args.floor_pairs),
                   "--baseline-repeats", str(args.baseline_repeats),
                   "--save-max", str(args.save_max), "--params", *args.params]
            if args.sf2:
                cmd += ["--sf2", args.sf2]
            if args.no_driver:
                cmd += ["--no-driver"]
            print(f"\n  ── process {k}/{args.processes}, attempt {att} ──")
            try:
                ret = subprocess.call(cmd)
            except KeyboardInterrupt:
                return 130
            if ret == 0 and part.exists():
                attempts[k] = att
                break
            if ret in (2, 3):
                print(f"  Worker refused to run (exit {ret}); stopping.")
                return ret
            print(f"  [SUPERVISOR] process {k} attempt {att} failed (exit {ret}); "
                  f"restarting it from scratch.")
        else:
            print(f"  [SUPERVISOR] process {k} failed {args.max_attempts} times; skipped.")
            attempts[k] = None

    return summarise(args, attempts)


def summarise(args, attempts: dict) -> int:
    rows = []
    for k in sorted(attempts):
        part = RESULTS / f"repeat_check_renders{args.suffix}_proc{k}.csv"
        if attempts[k] is None or not part.exists():
            continue
        with open(part, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    if not rows:
        print("  No process completed.")
        return 1
    out_r = RESULTS / f"repeat_check_renders{args.suffix}.csv"
    with open(out_r, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RENDER_COLS)
        w.writeheader()
        w.writerows(rows)
    for k in attempts:
        part = RESULTS / f"repeat_check_renders{args.suffix}_proc{k}.csv"
        if part.exists():
            part.unlink()

    num = lambda r, c: float(r[c]) if r[c] != "" else float("nan")
    summary = []
    print(f"\n{'=' * 78}")
    print(f"  Repeat-check summary: {len([a for a in attempts.values() if a])} of "
          f"{args.processes} processes completed")
    print(f"{'=' * 78}")
    for k in sorted(attempts):
        pr = [r for r in rows if int(r["process"]) == k]
        if not pr:
            continue
        fl = [r for r in pr if r["kind"] == "floor_b"]
        single = {m: num(fl[0], f"dev_{m}") for m in M.METRIC_NAMES}
        pooled = {m: max(num(r, f"dev_{m}") for r in fl) for m in M.METRIC_NAMES}
        base = [r for r in pr if r["param"] == "baseline"]
        frow = {"process": k, "attempts": attempts[k], "param": "baseline (floor)",
                "n_renders": len(base),
                "n_distinct": len({r["hash"] for r in base}),
                "n_abnormal": sum(int(r["abnormal"]) for r in base)}
        for m in M.METRIC_NAMES:
            frow[f"floor_single_{m}"] = single[m]
            frow[f"floor_pooled_{m}"] = pooled[m]
        summary.append(frow)
        print(f"\n  Process {k} (attempts {attempts[k]}): floor log-STFT single "
              f"{single['log_stft']:.4g}, pooled {pooled['log_stft']:.4g}; baseline "
              f"{frow['n_distinct']} distinct of {frow['n_renders']}")
        for p in sorted({r["param"] for r in pr if r["kind"] == "sweep"},
                        key=args.params.index):
            sw = [r for r in pr if r["kind"] == "sweep" and r["param"] == p]
            nonref = [r for r in sw if r["is_ref"] == "0"]
            raw = {m: float(np.mean([num(r, f"dev_{m}") for r in nonref])) for m in M.METRIC_NAMES}
            mx = {m: float(np.max([num(r, f"dev_{m}") for r in nonref])) for m in M.METRIC_NAMES}
            gated_s = [m for m in M.METRIC_NAMES if mx[m] <= GATE_K * single[m]]
            gated_p = [m for m in M.METRIC_NAMES if mx[m] <= GATE_K * pooled[m]]
            ab = [r for r in sw if r["abnormal"] == "1"]
            ref_ab = any(r["is_ref"] == "1" for r in ab)
            row = {"process": k, "attempts": attempts[k], "param": p,
                   "n_renders": len(sw), "n_distinct": len({r["hash"] for r in sw}),
                   "n_abnormal": len(ab), "ref_abnormal": int(ref_ab),
                   "abnormal_steps": "|".join(r["step"] for r in ab),
                   "gated_single_floor": ";".join(gated_s),
                   "gated_pooled_floor": ";".join(gated_p),
                   "survives_gate_single": int(len(gated_s) < len(M.METRIC_NAMES))}
            for m in M.METRIC_NAMES:
                row[f"raw_{m}"] = raw[m]
                row[f"max_{m}"] = mx[m]
            summary.append(row)
            print(f"    {p:<18} raw log-STFT {raw['log_stft']:>9.4g}  max {mx['log_stft']:>9.4g}"
                  f"  distinct {row['n_distinct']:>3}  abnormal {len(ab):>3}"
                  f"  ref abnormal {'yes' if ref_ab else 'no ':<3}"
                  f"  survives gate: {'YES' if row['survives_gate_single'] else 'no'}")
            for r in ab[:5]:
                print(f"        step {int(r['step']):>3} (p={float(r['value']):.2f}): peak "
                      f"{num(r, 'peak'):.3g}, LUFS {num(r, 'lufs'):.1f}, onset "
                      f"{num(r, 'onset_ms'):.1f} ms, end {num(r, 'end_ms'):.0f} ms, "
                      f"dist. to modal {num(r, 'dev_modal_log_stft'):.4g}")

    cols = sorted({c for r in summary for c in r},
                  key=lambda c: (c not in ("process", "attempts", "param"), c))
    out_s = RESULTS / f"repeat_check_summary{args.suffix}.csv"
    with open(out_s, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary:
            w.writerow({c: fmt(r.get(c, "")) for c in cols})

    print("\n  Earlier processes (01 worker logs, raw mean log-STFT):")
    for p in args.params:
        if p in EARLIER:
            print(f"    {p:<18} " + "   ".join(f"{d}: {v:g}" for d, v in EARLIER[p]))
    for p in args.params:
        hashes = {r["process"]: r["hash"] for r in rows
                  if r["param"] == p and r["is_ref"] == "1"}
        print(f"  Reference clip of {p} identical across processes: "
              f"{'yes' if len(set(hashes.values())) == 1 else 'no'}")
    print(f"\n  Renders CSV -> {out_r}")
    print(f"  Summary CSV -> {out_s}")
    print(f"  WAVs        -> {RESULTS / f'repeat_check{args.suffix}'}")
    return 0


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description="Repeat the FluidSynth Sweep Test of inert controls "
                    "in independent processes and log every render")
    ap.add_argument("--sf2", default=None, metavar="PATH",
                    help="SoundFont path (or the FLUIDSYNTH_SF2 environment variable)")
    ap.add_argument("--processes", type=int, default=3, metavar="N",
                    help="Independent processes (default 3; each takes well under a minute)")
    ap.add_argument("--params", nargs="+", default=DEFAULT_PARAMS, metavar="NAME",
                    help="Controls to sweep (default: gen.mod_hold gen.mod_decay "
                         "gen.mod_sustain); swept in canonical order")
    ap.add_argument("--floor-pairs", type=int, default=3, metavar="P",
                    help="Baseline pairs for the floor (default 3; pair 1 is the "
                         "single-pair floor of the canonical run)")
    ap.add_argument("--baseline-repeats", type=int, default=20, metavar="R",
                    help="Extra renders of the baseline vector (default 20)")
    ap.add_argument("--save-max", type=int, default=10, metavar="S",
                    help="Abnormal WAVs saved per group and process (default 10)")
    ap.add_argument("--max-attempts", type=int, default=5, metavar="A",
                    help="Restarts of a crashed process (default 5)")
    ap.add_argument("--no-driver", action="store_true",
                    help="Do not start FluidSynth's file audio driver; read the "
                         "clip with get_samples() only (checks that the driver causes the "
                         "differences; adds '_nodriver' to the output names)")
    ap.add_argument("--suffix", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--process-id", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--attempt", type=int, default=1, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.floor_pairs < 1 or args.processes < 1:
        ap.error("--floor-pairs and --processes must be >= 1")
    if args.suffix is None:
        args.suffix = f"_repeat{args.processes}" + ("_nodriver" if args.no_driver else "")
    sys.exit(run_worker(args) if args.worker else run_supervisor(args))


if __name__ == "__main__":
    main()
