# -*- coding: utf-8 -*-
"""
19_e6_patch_check.py
--------------------
Check the FM and additive Pedalboard-frame patches
(synths/pedalboard_arch_synth.py) BEFORE the long Sweep/Variance runs.
Renders audio (about 150 short clips, < 1 min).

For each patch:
  * the anchor (every parameter at 0.5) is rendered twice: deterministic?
    exact length, finite, not silent, peak, RMS, and the strongest spectral
    peak of the normalised clip;
  * every parameter is rendered at p = 0 and p = 1 with the others at 0.5 and
    compared with the anchor through the paper's own pipeline (-23 LUFS
    normalisation, five descriptors). A parameter that changes nothing at
    either end is listed: it may not be connected to the sound.

Output: results_v2/<synth>/patch_check.csv (one row per parameter and end).

Usage:
    python 19_e6_patch_check.py                    # both patches
    python 19_e6_patch_check.py --synth pedalboard_fm
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import conditioning as C
import metrics as M
import runlog

RESULTS_ROOT = ROOT / "results_v2"
E6 = {"pedalboard_fm": "Pedalboard FM", "pedalboard_add": "Pedalboard additive"}


def make(name: str):
    from synths import PedalboardFMSynth, PedalboardAdditiveSynth
    cls = PedalboardFMSynth if name == "pedalboard_fm" else PedalboardAdditiveSynth
    return cls(midi_file=C.MIDI_FILE, sample_rate=C.SAMPLE_RATE, duration_sec=C.CLIP_SEC)


def peak_hz(clip: np.ndarray, sr: int) -> float:
    seg = clip[: int(0.45 * sr)] * np.hanning(int(0.45 * sr))
    mag = np.abs(np.fft.rfft(seg, 1 << 19))
    fr = np.fft.rfftfreq(1 << 19, 1 / sr)
    band = fr > 30
    return float(fr[band][np.argmax(mag[band])])


def check(name: str) -> bool:
    print(f"\n{'=' * 70}\n  {E6[name]}\n{'=' * 70}")
    synth = make(name)
    names = synth.parameter_names
    base = C.baseline_vector(synth)
    print(f"  parameters    : {len(names)} (shared 28 + source {len(names) - 28})")

    t0 = time.time()
    a1 = np.asarray(synth.render(base))
    dt = time.time() - t0
    a2 = np.asarray(synth.render(base))
    ok = True
    det = bool(np.array_equal(a1, a2))
    print(f"  anchor        : {len(a1)} samples (expected {C.N_AUDIO}), render {dt:.2f} s, "
          f"deterministic {det}")
    print(f"                  peak {np.abs(a1).max():.4f}, RMS {np.sqrt(np.mean(a1 ** 2)):.4f}, "
          f"finite {np.isfinite(a1).all()}")
    if len(a1) != C.N_AUDIO or not np.isfinite(a1).all() or np.abs(a1).max() < 1e-6 or not det:
        print("  FAIL: anchor clip unusable or not deterministic")
        ok = False
    c0 = C.condition_clip(a1)
    print(f"  strongest peak: {peak_hz(c0, C.SAMPLE_RATE):.1f} Hz (normalised anchor clip, "
          f"first 0.45 s)")
    f0 = M.features(c0)

    rows, dead = [], []
    for i, n in enumerate(names):
        moved = False
        for end in (0.0, 1.0):
            v = base.copy()
            v[i] = end
            a = np.asarray(synth.render(v))
            c = C.condition_clip(a)
            d = M.deviations(M.features(c), f0)
            same = bool(np.array_equal(a, a1))
            moved |= not same
            rows.append({"parameter": n, "p": end, "identical_to_anchor": int(same),
                         "silent": int(np.abs(a).max() < 1e-6),
                         **{f"dev_{k}": f"{d[k]:.6g}" for k in M.METRIC_NAMES}})
        if not moved:
            dead.append(n)
    out = RESULTS_ROOT / name / "patch_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    silent = sorted({r["parameter"] for r in rows if r["silent"]})
    print(f"  extremes      : {len(names) - len(dead)} of {len(names)} parameters change the clip "
          f"at p = 0 or 1")
    print(f"  no change     : {', '.join(dead) if dead else 'none'}")
    print(f"  silent clips  : {', '.join(silent) if silent else 'none'}")
    print(f"  projected     : Sweep Test ≈ {len(names) * 101 * dt / 60:.0f} min, "
          f"Variance Test ≈ {len(names) * 128 * dt / 60:.0f} min")
    print(f"  CSV -> {out}")
    return ok


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Check the FM and additive Pedalboard patches")
    ap.add_argument("--synth", choices=sorted(E6), default=None)
    args = ap.parse_args()
    log_path = runlog.start("19_e6_patch_check", tag=args.synth or "both")
    print(f"  Log file: {log_path}")
    results = [check(s) for s in ([args.synth] if args.synth else list(E6))]
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
