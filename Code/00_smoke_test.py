# -*- coding: utf-8 -*-
"""
00_smoke_test.py
----------------
Fast end-to-end smoke test for ALL five synthesizer backends in one command.
Run this BEFORE starting the long analysis runs: any backend that would fail
an hour into a real sweep fails here within seconds instead.

Per backend (~10 renders, a few seconds each):
  1. Create the synth (missing SoundFont/library -> SKIP/FAIL, continue).
  2. Render the baseline twice -> length / finiteness / non-silence checks,
     determinism + render-noise floor (the Sweep Test gate input).
  3. Mini Sweep Test pipeline: G=3 sweep of the first analysed parameter,
     conditioning, 5-metric deviations vs the centre clip.
  4. Mini Variance Test pipeline: variance maps + summed per-cell variance over
     the same 3 clips.
  5. Measure per-clip render time -> projected duration of the REAL runs
     (Sweep Test: N x 101 renders, Variance Test: N x 128 renders).
FluidSynth also prints its configuration (offline rendering, generators,
the selected preset read back from the SoundFont) and checks that a preset
the SoundFont lacks is refused instead of silently keeping the previous
preset.

Nothing is written to results_v2/ — only the run log.

Usage:
    python 00_smoke_test.py
    python 00_smoke_test.py --sf2 /path/to/sf_GMbank.sf2
    python 00_smoke_test.py --synth pyo          # single backend
    python 00_smoke_test.py --synth fluidsynth --sf2 "..." --sf2-preset 48   # second preset
    python 00_smoke_test.py --device cuda        # TorchSynth on GPU
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import conditioning as C
import metrics as M
import runlog

BACKENDS = ["torchsynth", "pyo", "pedalboard", "csound", "fluidsynth"]
# FM and additive Pedalboard patches: tested only when named with --synth
E6_BACKENDS = ["pedalboard_fm", "pedalboard_add"]

_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
    # FM and additive sources in the Pedalboard frame
    "pedalboard_fm":  "Pedalboard FM",
    "pedalboard_add": "Pedalboard additive",
}

G_REAL = 101   # real Sweep Test grid size (for the time projection)
K_REAL = 128   # real Variance Test excitation count


def silence_fluidsynth() -> None:
    import ctypes
    from ctypes.util import find_library
    for name in ("libfluidsynth-3", "fluidsynth-3", "libfluidsynth-2",
                 "fluidsynth-2", "libfluidsynth", "fluidsynth"):
        path = find_library(name)
        if path:
            try:
                dll = ctypes.CDLL(path)
            except OSError:
                continue
            if hasattr(dll, "fluid_set_log_function"):
                dll.fluid_set_log_function.restype  = ctypes.c_void_p
                dll.fluid_set_log_function.argtypes = [ctypes.c_int, ctypes.c_void_p,
                                                       ctypes.c_void_p]
                for level in (1, 2, 3, 4):
                    dll.fluid_set_log_function(level, None, None)
            return


def make_synth(name: str, device: str, sf2: str | None,
               sf2_bank: int = 0, sf2_preset: int = 0):
    from synths import (TorchSynth, PyoSynth, FluidSynth, CsoundSynth, PedalboardSynth,
                        PedalboardFMSynth, PedalboardAdditiveSynth)
    kw = dict(midi_file=C.MIDI_FILE, sample_rate=C.SAMPLE_RATE,
              duration_sec=C.CLIP_SEC)
    if name == "torchsynth":
        return TorchSynth(**kw, device=device)
    if name == "pyo":
        return PyoSynth(**kw)
    if name == "pedalboard":
        return PedalboardSynth(**kw)
    if name == "pedalboard_fm":
        return PedalboardFMSynth(**kw)
    if name == "pedalboard_add":
        return PedalboardAdditiveSynth(**kw)
    if name == "csound":
        return CsoundSynth(**kw)
    if name == "fluidsynth":
        if sf2:
            os.environ["FLUIDSYNTH_SF2"] = sf2
        return FluidSynth(**kw, bank=sf2_bank, preset=sf2_preset)
    raise ValueError(name)


ABSENT_BANK = 5     # not in sf_GMbank.sf2 (bank 0 only); used to test the guard


def fluidsynth_preset_guard(synth) -> bool:
    """True if the wrapper refuses a preset the SoundFont lacks (it raises
    instead of silently keeping the previous preset).
    Loads the SoundFont and selects the program; plays no note."""
    from synths import FluidSynth
    probe = FluidSynth(midi_file=C.MIDI_FILE, soundfont_path=synth._sf2,
                       sample_rate=C.SAMPLE_RATE, duration_sec=C.CLIP_SEC,
                       bank=ABSENT_BANK, preset=0)
    try:
        probe.preset_name()
    except RuntimeError:
        return True
    return False


def fmt_dur(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def test_backend(name: str, device: str, sf2: str | None,
                 sf2_bank: int = 0, sf2_preset: int = 0) -> dict:
    r = {"synth": name, "status": "FAIL", "note": "", "render_s": float("nan"),
         "n_active": 0, "deterministic": None, "est1": "", "est2": ""}
    disp = _DISPLAY[name]
    print(f"\n{'=' * 66}\n  {disp}\n{'=' * 66}")

    # 1 — create
    t0 = time.time()
    try:
        synth = make_synth(name, device, sf2, sf2_bank, sf2_preset)
    except Exception as exc:
        msg = str(exc).splitlines()[0]
        r["note"] = f"create failed: {msg}"
        if name == "fluidsynth" and "SoundFont" in str(exc):
            r["status"] = "SKIP"
            print(f"  SKIP — no SoundFont. Pass --sf2 or set FLUIDSYNTH_SF2.")
        else:
            print(f"  FAIL at create: {msg}")
        return r
    if name == "fluidsynth":
        silence_fluidsynth()
    print(f"  create        : ok ({time.time() - t0:.1f}s)")
    if name == "fluidsynth":
        # the preset is selected and read back exactly as render() does it;
        # an absent preset must raise (no silent fallback to another preset)
        try:
            print(f"  configuration : {synth.describe()}")
        except RuntimeError as exc:
            r["note"] = f"preset: {exc}"
            print(f"  FAIL — {exc}")
            return r
        guard = fluidsynth_preset_guard(synth)
        print(f"  preset guard  : absent preset (bank {ABSENT_BANK}, program 0) "
              f"{'rejected' if guard else 'NOT rejected'}")
        if not guard:
            r["note"] = (f"absent preset not rejected (or bank {ABSENT_BANK} "
                         f"exists in this SoundFont)")
            print("  FAIL — the wrapper would fall back silently to another preset")
            return r

    baseline = C.baseline_vector(synth)
    active   = C.active_parameter_indices(synth)
    r["n_active"] = len(active)
    print(f"  parameters    : {len(active)} analysed / {synth.n_parameters} total")

    # 2 — baseline pair: sanity + determinism + noise floor
    # (warm-up render discarded first — matches the measurement protocol of
    # scripts 01/02/04; Pyo's first render per process is a one-off outlier)
    _ = synth.render(baseline)
    t0 = time.time()
    a1 = np.asarray(synth.render(baseline))
    r["render_s"] = time.time() - t0
    a2 = np.asarray(synth.render(baseline))

    problems = []
    if len(a1) != C.N_AUDIO:
        problems.append(f"length {len(a1)} != {C.N_AUDIO} "
                        f"(conditioning will pad/trim)")
    if not np.isfinite(a1).all():
        problems.append("non-finite samples!")
    if float(np.abs(a1).max()) < 1e-6:
        problems.append("baseline is silent!")
    for p in problems:
        print(f"  WARNING       : {p}")
    if "non-finite samples!" in problems or "baseline is silent!" in problems:
        r["note"] = "; ".join(problems)
        print("  FAIL — baseline render unusable")
        return r

    c1, c2 = C.condition_clip(a1), C.condition_clip(a2)
    floor = M.deviations(M.features(c2), M.features(c1))
    r["deterministic"] = all(v == 0.0 for v in floor.values())
    print(f"  render/clip   : {r['render_s']:.2f}s")
    print(f"  deterministic : {r['deterministic']}"
          + ("" if r["deterministic"] else
             "  (noise floor: " + ", ".join(f"{k}={v:.3g}" for k, v in floor.items()) + ")"))

    # 3 — mini Sweep Test pipeline (G=3 on the first analysed parameter)
    i = active[0]
    batch = np.tile(baseline, (3, 1))
    batch[:, i] = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    clips = [C.condition_clip(np.asarray(a)) for a in synth.render_batch(batch)]
    feats = [M.features(c) for c in clips]
    d_lo  = M.deviations(feats[0], feats[1])
    d_hi  = M.deviations(feats[2], feats[1])
    print(f"  mini sweep    : ok — '{synth.parameter_names[i]}' "
          f"rawSTFT dev at 0.0/1.0 = {d_lo['log_stft']:.4g} / {d_hi['log_stft']:.4g}")

    # 4 — mini Variance Test pipeline (variance maps over the 3 clips)
    maps = [M.variance_maps(c) for c in clips]
    v = {k: float(np.stack([m[k] for m in maps]).var(axis=0, ddof=1).sum())
         for k in M.VARIANCE_MAP_NAMES}
    if not all(np.isfinite(x) for x in v.values()):
        r["note"] = "non-finite variance"
        print("  FAIL — variance maps produced non-finite values")
        return r
    print(f"  mini variance : ok — V(log_stft) over 3 clips = {v['log_stft']:.4g}")

    # 5 — projections for the real runs
    est1 = len(active) * G_REAL * r["render_s"]
    est2 = len(active) * K_REAL * r["render_s"]
    r["est1"], r["est2"] = fmt_dur(est1), fmt_dur(est2)
    print(f"  projected     : Sweep ≈ {r['est1']}   Variance ≈ {r['est2']}"
          f"   ({len(active)}×{G_REAL} / {len(active)}×{K_REAL} renders)")

    r["status"] = "PASS"
    return r


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(description="Fast all-backend smoke test")
    ap.add_argument("--synth", default=None, choices=BACKENDS + E6_BACKENDS,
                    help="Test a single backend (default: all five)")
    ap.add_argument("--device", default="cpu",
                    help="Torch device for TorchSynth (default cpu)")
    ap.add_argument("--sf2", default=None, metavar="PATH",
                    help="SoundFont for FluidSynth (or FLUIDSYNTH_SF2 env var)")
    ap.add_argument("--sf2-bank", type=int, default=0,
                    help="FluidSynth only: SoundFont bank (default 0)")
    ap.add_argument("--sf2-preset", type=int, default=0,
                    help="FluidSynth only: SoundFont program 0-127 (default 0 = the "
                         "canonical piano; the second-preset check uses 48)")
    args = ap.parse_args()
    if not (0 <= args.sf2_preset <= 127) or not (0 <= args.sf2_bank <= 128):
        ap.error("--sf2-preset must be 0..127 and --sf2-bank 0..128")

    log_path = runlog.start("00_smoke_test", tag=args.synth or "all")
    print(f"  Log file: {log_path}")
    print(f"  Trigger : note {C.MIDI_NOTE}, velocity {C.VELOCITY}, "
          f"clip {C.CLIP_SEC}s @ {C.SAMPLE_RATE} Hz | {C.NORM_METHOD}")

    results = []
    for name in ([args.synth] if args.synth else BACKENDS):
        try:
            results.append(test_backend(name, args.device, args.sf2,
                                        args.sf2_bank, args.sf2_preset))
        except KeyboardInterrupt:
            print("\n  Interrupted.")
            sys.exit(130)
        except Exception:
            print(f"  FAIL — unexpected error in {name}:")
            traceback.print_exc(file=sys.stdout)
            results.append({"synth": name, "status": "FAIL",
                            "note": "unexpected error (see traceback)",
                            "render_s": float("nan"), "n_active": 0,
                            "deterministic": None, "est1": "", "est2": ""})

    print(f"\n{'=' * 66}")
    print("  SUMMARY")
    print(f"{'=' * 66}")
    print(f"  {'synth':<12} {'status':<6} {'params':>6} {'s/clip':>7} "
          f"{'determ.':>8} {'~Test1':>7} {'~Test2':>7}")
    for r in results:
        det = {True: "yes", False: "NO", None: "-"}[r["deterministic"]]
        sec = f"{r['render_s']:.2f}" if np.isfinite(r["render_s"]) else "-"
        print(f"  {r['synth']:<12} {r['status']:<6} {r['n_active']:>6} {sec:>7} "
              f"{det:>8} {r['est1']:>7} {r['est2']:>7}"
              + (f"   {r['note']}" if r["note"] else ""))

    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    print(f"\n  {'ALL CLEAR — safe to start the real runs.' if n_fail == 0 else str(n_fail) + ' BACKEND(S) FAILED — fix before long runs.'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
