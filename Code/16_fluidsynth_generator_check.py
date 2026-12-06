# -*- coding: utf-8 -*-
"""
16_fluidsynth_generator_check.py
--------------------------------
Check the SF2 generator mapping of the FluidSynth wrapper (generator IDs,
offset semantics, and the effect of every generator at both extremes).

Renders offline only (no audio driver), 63 clips plus one warm-up:
  1. the baseline vector WITHOUT generators,
     twice: the two clips must be identical (offline determinism);
  2. the baseline vector WITH generators applied. Every offset is exactly 0
     at p = 0.5, so with FluidSynth's offset semantics ("Apply an offset to
     a SoundFont generator") this clip must be bit-identical to (1). A
     difference would mean the values act as absolute replacements and the
     mapping would be wrong;
  3. each of the 29 generator parameters at p = 0 and at p = 1, all other
     parameters at the anchor, generators applied.

For every clip: hash, peak, integrated loudness, onset and end of the sound,
dominant frequency in the first second, and the log-STFT deviation from the
baseline clip after loudness normalisation (the Sweep Test's metric).
A generator counts as live if either extreme changes the clip. Controls can
still be legitimately inert at both extremes (e.g. an effect whose summed
value clamps at its legal limit); the table shows what each one does.

Output: results_v2/fluidsynth/generator_check.csv  (+ console table)

--recheck: renders the same clips, writes generator_check_recheck.csv
instead, and compares every clip's hash with the stored generator_check.csv.
All hashes equal = later wrapper changes (e.g. the preset verification in
synths/fluidsynth_synth._select_program) leave the canonical piano renders
bit-identical. Exit 1 otherwise.

Usage:
    python 16_fluidsynth_generator_check.py --sf2 /path/to/sf_GMbank.sf2
    python 16_fluidsynth_generator_check.py --sf2 "..." --recheck
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import conditioning as C
import metrics as M
import runlog

OUT = ROOT / "results_v2" / "fluidsynth" / "generator_check.csv"
OUT_RECHECK = OUT.with_name("generator_check_recheck.csv")
COLS =["param", "p", "status", "changed", "hash", "peak", "lufs", "onset_ms",
        "end_ms", "f_dom_hz", "dev_log_stft", "dev_rms", "dev_centroid", "error"]


def silence_fluidsynth_c_logging() -> bool:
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
                dll.fluid_set_log_function.restype = ctypes.c_void_p
                dll.fluid_set_log_function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
                for level in (1, 2, 3, 4):
                    dll.fluid_set_log_function(level, None, None)
                return True
    return False


def make(sf2: str | None, generators: bool):
    from synths import FluidSynth
    if sf2:
        os.environ["FLUIDSYNTH_SF2"] = sf2
    return FluidSynth(midi_file=C.MIDI_FILE, sample_rate=C.SAMPLE_RATE,
                      duration_sec=C.CLIP_SEC, start_audio_driver=False,
                      apply_generators=generators)


def diag(x: np.ndarray) -> dict:
    a = np.abs(x)
    loud = np.flatnonzero(a > 1e-3)
    seg = x[:C.SAMPLE_RATE].astype(np.float64)
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / C.SAMPLE_RATE)
    band = (freqs >= 30) & (freqs <= 8000)
    try:
        lufs = float(C._METER.integrated_loudness(x.astype(np.float64)[:, None]))
    except Exception:
        lufs = float("nan")
    return {
        "hash": hashlib.md5(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()[:12],
        "peak": float(a.max()),
        "lufs": lufs,
        "onset_ms": float(loud[0] / C.SAMPLE_RATE * 1000) if loud.size else float("nan"),
        "end_ms": float(loud[-1] / C.SAMPLE_RATE * 1000) if loud.size else float("nan"),
        "f_dom_hz": float(freqs[band][np.argmax(spec[band])]) if a.max() > 0 else float("nan"),
    }


def fmt(v) -> str:
    if isinstance(v, float):
        return "" if np.isnan(v) else f"{v:.6g}"
    return str(v)


def compare_hashes(ref_path: Path, rows: list[dict]) -> tuple[int, int, list[str]]:
    """Compare each clip's hash with the reference CSV, keyed by (param, p).
    Returns (clips in both, clips with equal hashes, list of differences); a
    clip missing on either side counts as a difference."""
    with open(ref_path, newline="", encoding="utf-8") as f:
        ref = {(r["param"], float(r["p"])): r["hash"] for r in csv.DictReader(f)}
    diffs, seen, n_same = [], set(), 0
    for r in rows:
        key = (r["param"], float(r["p"]))
        seen.add(key)
        if key not in ref:
            diffs.append(f"{key[0]} p={key[1]:g}: not in the reference")
        elif str(r.get("hash", "")) != ref[key]:
            diffs.append(f"{key[0]} p={key[1]:g}: {ref[key]} -> {r.get('hash', '')}")
        else:
            n_same += 1
    for key in sorted(set(ref) - seen):
        diffs.append(f"{key[0]} p={key[1]:g}: in the reference, not rendered")
    return len(seen & set(ref)), n_same, diffs


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Check the FluidSynth "
                                             "SF2 generator mapping (renders ~64 clips)")
    ap.add_argument("--sf2", default=None, metavar="PATH",
                    help="SoundFont path (or the FLUIDSYNTH_SF2 environment variable)")
    ap.add_argument("--recheck", action="store_true",
                    help="write generator_check_recheck.csv and compare every clip's "
                         "hash with the stored generator_check.csv")
    args = ap.parse_args()
    out = OUT_RECHECK if args.recheck else OUT
    if args.recheck and not OUT.exists():
        sys.exit(f"  ERROR: --recheck needs the reference {OUT}")

    log_path = runlog.start("16_fluidsynth_generator_check",
                            tag="recheck" if args.recheck else "")
    print(f"  Log file     : {log_path}")
    print(f"  Normalisation: {C.NORM_METHOD}")
    if not C.NORM_METHOD.startswith("EBU"):
        sys.exit("  ERROR: pyloudnorm is not available in this interpreter. "
                 "Use the environment of the 01/02 runs.")

    plain = make(args.sf2, generators=False)
    repaired = make(args.sf2, generators=True)
    # presets selected and read back as render() does (raises if absent)
    print(f"  Without gens : {plain.describe()}")
    print(f"  With gens    : {repaired.describe()}")
    print(f"  C-library log: {'silenced' if silence_fluidsynth_c_logging() else 'not silenced'}")
    names = plain.parameter_names
    base = C.baseline_vector(plain)

    _ = plain.render(base)                                    # warm-up, discarded
    x0 = np.asarray(plain.render(base), np.float32)
    x0b = np.asarray(plain.render(base), np.float32)
    x1 = np.asarray(repaired.render(base), np.float32)
    d0, d0b, d1 = diag(x0), diag(x0b), diag(x1)
    f_base = M.features(C.condition_clip(x0))
    det_ok = d0["hash"] == d0b["hash"]
    sem_ok = d0["hash"] == d1["hash"]
    print(f"\n  1. Baseline without generators, two renders identical: "
          f"{'YES' if det_ok else 'NO'}  ({d0['hash']}, {d0b['hash']})")
    print(f"  2. Baseline with generators (all offsets 0) identical to 1: "
          f"{'YES -> offset semantics confirmed' if sem_ok else 'NO -> values are NOT plain offsets; stop and report'}"
          f"  ({d1['hash']})")
    print(f"     baseline: peak {d0['peak']:.5f}, {d0['lufs']:.1f} LUFS, onset {d0['onset_ms']:.1f} ms, "
          f"end {d0['end_ms']:.0f} ms, dominant {d0['f_dom_hz']:.1f} Hz")

    rows = [{"param": "baseline (no generators)", "p": 0.5, "status": "ok",
             "changed": 0, **d0, "dev_log_stft": 0.0, "dev_rms": 0.0, "dev_centroid": 0.0, "error": ""},
            {"param": "baseline (generators, offsets 0)", "p": 0.5, "status": "ok",
             "changed": int(not sem_ok), **d1, "dev_log_stft": float("nan"),
             "dev_rms": float("nan"), "dev_centroid": float("nan"), "error": ""}]
    gens = [i for i, n in enumerate(names) if n.startswith("gen.")]
    print(f"\n  3. {len(gens)} generator parameters at p = 0 and p = 1 (generators applied):")
    print(f"     {'parameter':<18} {'p':>3} {'chg':>3} {'LUFS':>6} {'peak':>8} {'onset':>6} "
          f"{'end':>6} {'f_dom':>8} {'dev log-STFT':>12}")
    live = []
    for i in gens:
        changed_any = False
        for p in (0.0, 1.0):
            vec = base.copy()
            vec[i] = p
            row = {"param": names[i], "p": p}
            try:
                x = np.asarray(repaired.render(vec), np.float32)
                d = diag(x)
                dev = M.deviations(M.features(C.condition_clip(x)), f_base)
                changed = d["hash"] != d0["hash"]
                changed_any |= changed
                row.update(status="ok", changed=int(changed), **d,
                           dev_log_stft=dev["log_stft"], dev_rms=dev["rms"],
                           dev_centroid=dev["centroid"], error="")
                print(f"     {names[i]:<18} {p:>3.0f} {'yes' if changed else 'no':>3} "
                      f"{d['lufs']:>6.1f} {d['peak']:>8.5f} {d['onset_ms']:>6.1f} "
                      f"{d['end_ms']:>6.0f} {d['f_dom_hz']:>8.1f} {dev['log_stft']:>12.4g}")
            except Exception as exc:                          # keep going; report all
                row.update(status="ERROR", changed="", hash="", peak=float("nan"),
                           lufs=float("nan"), onset_ms=float("nan"), end_ms=float("nan"),
                           f_dom_hz=float("nan"), dev_log_stft=float("nan"),
                           dev_rms=float("nan"), dev_centroid=float("nan"),
                           error=f"{type(exc).__name__}: {exc}")
                print(f"     {names[i]:<18} {p:>3.0f} ERROR {type(exc).__name__}: {exc}")
            rows.append(row)
        if changed_any:
            live.append(names[i])

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            w.writerow([fmt(r.get(c, "")) for c in COLS])
    dead = [names[i] for i in gens if names[i] not in live]
    n_err = sum(1 for r in rows if r["status"] == "ERROR")
    print(f"\n  Summary: offline determinism {'OK' if det_ok else 'FAILED'}; offset semantics "
          f"{'OK' if sem_ok else 'FAILED'}; {len(live)} of {len(gens)} generators change the "
          f"clip at p = 0 or p = 1; render errors: {n_err}")
    print(f"  No change at either extreme: {', '.join(dead) if dead else 'none'}")
    print(f"  CSV -> {out}")
    same_ok = True
    if args.recheck:
        n_cmp, n_same, diffs = compare_hashes(OUT, rows)
        same_ok = not diffs
        print(f"\n  Recheck against {OUT.name}: {n_same} of {n_cmp} clips bit-identical"
              + ("" if same_ok else f"; {len(diffs)} difference(s):"))
        for d in diffs:
            print(f"     {d}")
        print(f"  RECHECK {'PASSED: the canonical renders are unchanged' if same_ok else 'FAILED'}")
    if not (det_ok and sem_ok) or n_err or not same_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
