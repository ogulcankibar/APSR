# -*- coding: utf-8 -*-
"""
10_export_sweep_audio.py
------------------------
Export Sweep Test audio. Script 01 renders the 101-step sweep but keeps only
the fingerprints, so no sweep clips exist on disk; this script renders the
sweep again for chosen parameters and writes the conditioned clips as WAVs.

It deliberately writes NOTHING into the result CSVs. Re-running
01_perturbation_sensitivity.py with an export flag would have been simpler,
but it would overwrite perturbation_sensitivity.csv — and on FluidSynth, whose
renders are not reproducible across processes, the re-run would produce
different numbers from the ones reported in the paper. This script only ever
creates audio.

Selection (default: the five highest-ranked parameters by S_i):
    --top N            the N highest-ranked parameters of that backend
    --params a,b,c     explicit parameter identifiers
    --all              every analysed parameter (expensive; see below)

Resolution:
    --steps G          number of sweep values, default 101 (the paper's grid).
                       Use a smaller odd number (11, 21) for a browsable set;
                       the values always span 0..1 inclusive and include 0.5
                       when G is odd.

Cost: one render per value per parameter. The full grid for one parameter is
101 renders; --all --steps 101 is N x 101, i.e. the entire Sweep Test again
(hours on the sequential backends).

Output: results_v2/<synth>/audio_cache_sweep/p<idx>_<name>/sweep<g>_v<val>.wav

Usage:
    python 10_export_sweep_audio.py --synth torchsynth --device cuda
    python 10_export_sweep_audio.py --synth pyo --top 3 --steps 21
    python 10_export_sweep_audio.py --synth csound --params flt.type,del.mix
    python 10_export_sweep_audio.py --synth fluidsynth --sf2 /path/to/soundfont.sf2
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import conditioning as C
import runlog

RESULTS_ROOT = ROOT / "results_v2"

_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
}


def make_synth(name: str, device: str, sf2: str | None):
    from synths import TorchSynth, PyoSynth, FluidSynth, CsoundSynth, PedalboardSynth
    kw = dict(midi_file=C.MIDI_FILE, sample_rate=C.SAMPLE_RATE,
              duration_sec=C.CLIP_SEC)
    if name == "torchsynth":
        return TorchSynth(**kw, device=device)
    if name == "pyo":
        return PyoSynth(**kw)
    if name == "pedalboard":
        return PedalboardSynth(**kw)
    if name == "csound":
        return CsoundSynth(**kw)
    if name == "fluidsynth":
        if sf2:
            os.environ["FLUIDSYNTH_SF2"] = sf2
        return FluidSynth(**kw)
    raise ValueError(name)


def silence_fluidsynth() -> None:
    import ctypes
    from ctypes.util import find_library
    for nm in ("libfluidsynth-3", "fluidsynth-3", "libfluidsynth-2",
               "fluidsynth-2", "libfluidsynth", "fluidsynth"):
        path = find_library(nm)
        if not path:
            continue
        try:
            dll = ctypes.CDLL(path)
        except OSError:
            continue
        if hasattr(dll, "fluid_set_log_function"):
            dll.fluid_set_log_function.restype = ctypes.c_void_p
            dll.fluid_set_log_function.argtypes = [ctypes.c_int, ctypes.c_void_p,
                                                   ctypes.c_void_p]
            for level in (1, 2, 3, 4):
                dll.fluid_set_log_function(level, None, None)
        return


def _safe(name: str) -> str:
    return re.sub(r"[^\w.\-]", "_", name)


def ranked_names(synth: str) -> list[str]:
    """Parameter identifiers ordered by the released Sweep Test score."""
    path = RESULTS_ROOT / synth / "perturbation_sensitivity.csv"
    if not path.exists():
        return []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append((float(row["S_i"]), row["param_name"]))
    return [n for _, n in sorted(rows, key=lambda r: -r[0])]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser(
        description="Export Sweep Test audio (writes no result files)",
        formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--synth", default="torchsynth", choices=sorted(_DISPLAY))
    ap.add_argument("--top", type=int, default=5, metavar="N",
                    help="Export the N highest-ranked parameters (default 5)")
    ap.add_argument("--params", default=None, metavar="A,B",
                    help="Explicit parameter identifiers, comma-separated")
    ap.add_argument("--all", action="store_true",
                    help="Every analysed parameter (expensive)")
    ap.add_argument("--steps", type=int, default=101, metavar="G",
                    help="Sweep values per parameter, spanning 0..1 inclusive\n"
                         "(default 101, the paper's grid). --steps 5 gives\n"
                         "exactly 0.00, 0.25, 0.50, 0.75, 1.00 — the five\n"
                         "values shown in the spectrogram figures.")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sf2", default=None, metavar="PATH")
    ap.add_argument("--out-suffix", default="", metavar="SFX",
                    help="Suffix for the output folder name")
    ap.add_argument("--reference", action="store_true",
                    help="Export only the reference clip: every analysed\n"
                         "parameter at 0.5 (the Sweep Test reference and the\n"
                         "Sobol background). One render, one file.")
    args = ap.parse_args()

    log_path = runlog.start("10_export_sweep_audio", tag=args.synth)
    print(f"  Log file: {log_path}\n")

    # Announce before the slow part: creating TorchSynth pulls in torch and,
    # with --device cuda, initialises the CUDA driver, which can take the best
    # part of a minute on a cold start and otherwise looks like a hang.
    print(f"  Initialising {_DISPLAY[args.synth]} ...", flush=True)
    if args.synth == "torchsynth":
        print("  (first torch/CUDA import may take up to a minute)", flush=True)

    synth = make_synth(args.synth, args.device, args.sf2)
    if args.synth == "fluidsynth":
        silence_fluidsynth()
        # preset selected and read back as render() does (raises if absent)
        print(f"  FluidSynth   : {synth.describe()}", flush=True)

    # Seed after the backend is up: torch is only seeded when the backend has
    # actually loaded it, so the non-torch backends never pay for the import.
    np.random.seed(C.SEED)
    random.seed(C.SEED)
    torch = sys.modules.get("torch")
    torch_seeded = torch is not None
    if torch_seeded:
        torch.manual_seed(C.SEED)

    baseline = C.baseline_vector(synth)
    active   = C.active_parameter_indices(synth)
    names    = synth.parameter_names
    by_name  = {names[i]: i for i in active}

    out_root = RESULTS_ROOT / args.synth / f"audio_cache_sweep{args.out_suffix}"

    # ── reference clip only ──────────────────────────────────────────────────
    if args.reference:
        print("=" * 70)
        print(f"  Reference clip — {_DISPLAY[args.synth]}")
        print(f"  Every analysed parameter at 0.5"
              + (", trigger properties pinned" if args.synth == "fluidsynth" else ""))
        print(f"  Conditioning : {C.NORM_METHOD}")
        print("=" * 70)
        _ = synth.render(baseline)                      # discarded warm-up
        clip = C.condition_clip(np.asarray(synth.render(baseline)))
        out_root.mkdir(parents=True, exist_ok=True)
        path = out_root / "reference_v0.5000.wav"
        wavfile.write(str(path), C.SAMPLE_RATE,
                      (np.clip(clip, -1.0, 1.0) * 32767.0).astype(np.int16))
        print(f"  Reference -> {path}")
        return

    # ── choose parameters ────────────────────────────────────────────────────
    if args.params:
        wanted = [p.strip() for p in args.params.split(",") if p.strip()]
        missing = [p for p in wanted if p not in by_name]
        if missing:
            print(f"  ERROR: not analysed parameters of {args.synth}: {missing}")
            sys.exit(1)
    elif args.all:
        wanted = [names[i] for i in active]
    else:
        ranked = ranked_names(args.synth)
        if not ranked:
            print("  ERROR: no perturbation_sensitivity.csv; use --params or --all.")
            sys.exit(1)
        wanted = [n for n in ranked if n in by_name][:args.top]

    G      = args.steps
    values = np.linspace(0.0, 1.0, G, dtype=np.float32)

    print("=" * 70)
    print(f"  Sweep audio export — {_DISPLAY[args.synth]}")
    print(f"  Parameters   : {len(wanted)}  ({', '.join(wanted[:6])}"
          f"{' ...' if len(wanted) > 6 else ''})")
    print(f"  Values       : {G} per parameter, 0.0 to 1.0"
          + ("  (includes 0.5)" if G % 2 == 1 else "  (no exact 0.5)"))
    print(f"  Renders      : {len(wanted) * G}")
    print(f"  Conditioning : {C.NORM_METHOD}")
    print(f"  Output       : {out_root}")
    print(f"  Seeds        : 42 (torch {'seeded' if torch_seeded else 'absent'})")
    print("=" * 70)

    # Discarded warm-up render: the first render of a process is a one-off
    # outlier on some backends (Pyo), exactly as in scripts 01/02/04.
    _ = synth.render(baseline)

    t0 = time.time()
    for k, name in enumerate(wanted, 1):
        idx   = by_name[name]
        batch = np.tile(baseline, (G, 1))
        batch[:, idx] = values
        t_p    = time.time()
        audios = synth.render_batch(batch)
        folder = out_root / f"p{idx:02d}_{_safe(name)}"
        folder.mkdir(parents=True, exist_ok=True)
        for g in range(G):
            clip = C.condition_clip(np.asarray(audios[g]))
            data = np.clip(clip, -1.0, 1.0)
            wavfile.write(str(folder / f"sweep{g:03d}_v{values[g]:.4f}.wav"),
                          C.SAMPLE_RATE, (data * 32767.0).astype(np.int16))
        eta = (time.time() - t0) / k * (len(wanted) - k)
        print(f"  [{k:>3d}/{len(wanted)}]  {name:<28} {G} clips  "
              f"{time.time() - t_p:5.1f}s  ETA {int(eta // 60)}m{int(eta % 60):02d}s")

    total = time.time() - t0
    print(f"\n  Done in {int(total // 60)}m{int(total % 60):02d}s — "
          f"{len(wanted) * G} clips")
    print(f"  WAVs -> {out_root}")


if __name__ == "__main__":
    main()
