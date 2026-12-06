# -*- coding: utf-8 -*-
"""
00_selftest_phase1.py
---------------------
Sanity checks for the Phase 1 modules (conditioning.py, metrics.py) using
synthetic signals only — no synthesizer backends are touched.

Run:
    python 00_selftest_phase1.py
Exit code 0 = all checks passed.
"""

from __future__ import annotations

import sys

import numpy as np

import conditioning as C
import metrics as M
import runlog

runlog.start("00_selftest_phase1")

np.random.seed(C.SEED)

_results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def sine(freq: float, gain: float = 0.5, n: int = C.N_AUDIO) -> np.ndarray:
    t = np.arange(n) / C.SAMPLE_RATE
    return (gain * np.sin(2 * np.pi * freq * t)).astype(np.float64)


print("=" * 64)
print("  Phase 1 self-test — conditioning.py + metrics.py")
print(f"  Loudness method: {C.NORM_METHOD}")
print("=" * 64)

# ── conditioning ───────────────────────────────────────────────────────────────

print("\nconditioning.py")

# 1. MIDI trigger matches the standard
note, dur, vel = C.load_midi_trigger()
check("MIDI trigger is A4 / 1.0 s / velocity 64",
      note == 69 and abs(dur - 1.0) < 1e-3 and vel == 64,
      f"note={note}, dur={dur:.3f}, vel={vel}")

# 2. ensure_length pads and trims to exactly N_AUDIO
check("ensure_length pads short clips",
      len(C.ensure_length(np.ones(1000))) == C.N_AUDIO)
check("ensure_length trims long clips",
      len(C.ensure_length(np.ones(C.N_AUDIO + 999))) == C.N_AUDIO)

# 3. Loudness normalisation equalises different gains
a_quiet = C.condition_clip(sine(440, gain=0.05))
a_loud  = C.condition_clip(sine(440, gain=0.90))
r_q, r_l = M.rms(a_quiet), M.rms(a_loud)
ratio = r_q / r_l
check("normalise_lufs equalises gain (RMS ratio ~ 1)",
      0.95 < ratio < 1.05, f"ratio={ratio:.4f}")

# 4. Silence passes through the gate without error
silent = C.condition_clip(np.zeros(C.N_AUDIO))
check("silence passes gate unchanged", float(np.abs(silent).max()) == 0.0)

# 5. Baseline vector pins FluidSynth velocity AND cc.volume (cc.volume is a
#    pure master gain -> pinned + excluded, N=48)
class _FakeFluid:
    n_parameters = 3
    parameter_names = ["note.velocity", "cc.volume", "cc.pan"]

fake = _FakeFluid()
base = C.baseline_vector(fake)
act  = C.active_parameter_indices(fake)
check("baseline pins note.velocity and cc.volume to 64/127",
      abs(base[0] - 64 / 127) < 1e-6 and abs(base[1] - 64 / 127) < 1e-6
      and base[2] == 0.5,
      f"base={np.round(base, 4).tolist()}")
check("active indices exclude note.velocity and cc.volume", act == [2])

# ── metrics ────────────────────────────────────────────────────────────────────

print("\nmetrics.py")

a440 = C.condition_clip(sine(440))
a880 = C.condition_clip(sine(880))

f440 = M.features(a440)
f880 = M.features(a880)

# 6. Shapes per spec
T_expected = 1 + (C.N_AUDIO - M.N_FFT) // M.HOP
check("log_stft shape [513, T]",
      f440["log_stft"].shape == (M.N_FFT // 2 + 1, T_expected),
      f"shape={f440['log_stft'].shape}, T_expected={T_expected}")
check("log_mel shape [128, T]", f440["log_mel"].shape == (M.N_MELS, T_expected))
check("mfcc shape [40, T]", f440["mfcc"].shape == (M.N_MFCC, T_expected))

# 7. Centroid tracks frequency
check("centroid(440) < centroid(880)",
      f440["centroid"] < f880["centroid"],
      f"{f440['centroid']:.0f} Hz vs {f880['centroid']:.0f} Hz")

# 8. Self-deviation is exactly zero; cross-deviation is positive on all metrics
d_self  = M.deviations(f440, f440)
d_cross = M.deviations(f880, f440)
check("deviation vs itself is 0 on all metrics",
      all(v == 0.0 for v in d_self.values()))
check("440->880 deviation positive on spectral metrics",
      all(d_cross[m] > 0 for m in ["log_stft", "log_mel", "mfcc", "centroid"]),
      ", ".join(f"{k}={v:.3g}" for k, v in d_cross.items()))

# 9. Conditioning removes pure gain: deviations of a x4 gain copy are tiny
#    compared to a genuine spectral change
a440_louder = C.condition_clip(sine(440, gain=0.20))   # same tone, other gain
d_gain = M.deviations(M.features(a440_louder), f440)
check("gain-only change ~ eliminated by conditioning",
      d_gain["log_mel"] < 0.05 * d_cross["log_mel"],
      f"gain log_mel={d_gain['log_mel']:.3g} vs spectral {d_cross['log_mel']:.3g}")

# 10. min-max normalisation: constant column -> zeros; range -> [0, 1]
mm = M.minmax_columns(np.array([[1.0, 5.0], [1.0, 7.0], [1.0, 9.0]]))
check("minmax: constant column -> 0",
      np.allclose(mm[:, 0], 0) and mm[:, 1].min() == 0 and mm[:, 1].max() == 1)

# 11. S_i behaviour: a responsive sweep scores higher than a flat sweep
freqs   = np.linspace(300, 1200, 10)
sweep   = [M.deviations(M.features(C.condition_clip(sine(f))), f440) for f in freqs]
flat    = [M.deviations(M.features(C.condition_clip(sine(440))), f440) for _ in range(10)]
s_resp, per_metric, _ = M.sensitivity_index(sweep)
s_flat, _, _          = M.sensitivity_index(flat)
check("S_i: responsive sweep >> flat sweep",
      s_resp > 10 * max(s_flat, 1e-12),
      f"S_responsive={s_resp:.4f}, S_flat={s_flat:.6f}")
check("per-metric means are in [0, 1]",
      all(0.0 <= v <= 1.0 for v in per_metric.values()))

# 11b. Noise gate: pure render noise below the floor is zeroed; real signal
#      above the floor is untouched
rng = np.random.default_rng(C.SEED)
noise_rows  = [{m: abs(rng.normal(0, 1e-4)) for m in M.METRIC_NAMES} for _ in range(10)]
floor       = {m: 1e-3 for m in M.METRIC_NAMES}     # noise sits below 3x floor
s_noise, _, gated_n = M.sensitivity_index(noise_rows, noise_floor=floor)
s_real, _, gated_r  = M.sensitivity_index(sweep, noise_floor={m: 1e-6 for m in M.METRIC_NAMES})
check("noise gate zeroes sub-floor metrics",
      s_noise == 0.0 and len(gated_n) == len(M.METRIC_NAMES),
      f"S_noise={s_noise}, gated={len(gated_n)}/5")
check("noise gate leaves real signal untouched",
      abs(s_real - s_resp) < 1e-12 and gated_r == [])

# 12. Sobol feature scalars: five finite values, centroid consistent
fs = M.feature_scalars(a440)
check("feature_scalars returns 5 finite values",
      len(fs) == 5 and all(np.isfinite(v) for v in fs.values()),
      ", ".join(f"{k}={v:.3g}" for k, v in fs.items()))

# ── Summary ────────────────────────────────────────────────────────────────────

n_fail = sum(1 for _, ok, _ in _results if not ok)
print("\n" + "=" * 64)
print(f"  {len(_results) - n_fail}/{len(_results)} checks passed"
      + ("" if n_fail == 0 else f"  —  {n_fail} FAILED"))
print("=" * 64)
sys.exit(1 if n_fail else 0)
