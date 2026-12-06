# -*- coding: utf-8 -*-
"""
synths/torchsynth_synth.py
--------------------------
TorchSynth child class — wraps TorchSynthDifferentiable.

Parameter layout: 76 synthesis parameters (normalized [0, 1]).
MIDI keyboard values (indices 10-11 in the 78-param tensor) are injected
internally from the MIDI file and are NOT part of the 76-param vector.
They are encoded with the synth's own ranges and checked by decoding them
back at construction.

Requirements: PyTorch (already installed).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# Make Code/ importable when this module is imported standalone
_CODE = Path(__file__).parent.parent
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

from synths.base_synth import Synth  # noqa: E402

# ── Parameter metadata ─────────────────────────────────────────────────────────

_PARAM_NAMES: list[str] = [
    "adsr1.attack",     "adsr1.decay",     "adsr1.sustain",     "adsr1.release",    "adsr1.alpha",
    "adsr2.attack",     "adsr2.decay",     "adsr2.sustain",     "adsr2.release",    "adsr2.alpha",
    "lfo1.frequency",   "lfo1.mod_depth",  "lfo1.initial_phase",
    "lfo1.sin",         "lfo1.tri",        "lfo1.saw",          "lfo1.rsaw",        "lfo1.sqr",
    "lfo1_amp.attack",  "lfo1_amp.decay",  "lfo1_amp.sustain",  "lfo1_amp.release", "lfo1_amp.alpha",
    "lfo1_rate.attack", "lfo1_rate.decay", "lfo1_rate.sustain", "lfo1_rate.release","lfo1_rate.alpha",
    "lfo2.frequency",   "lfo2.mod_depth",  "lfo2.initial_phase",
    "lfo2.sin",         "lfo2.tri",        "lfo2.saw",          "lfo2.rsaw",        "lfo2.sqr",
    "lfo2_amp.attack",  "lfo2_amp.decay",  "lfo2_amp.sustain",  "lfo2_amp.release", "lfo2_amp.alpha",
    "lfo2_rate.attack", "lfo2_rate.decay", "lfo2_rate.sustain", "lfo2_rate.release","lfo2_rate.alpha",
    "mixer.vco1",       "mixer.vco2",      "mixer.noise",
    "mm.adsr1_vco1p",   "mm.adsr1_vco1a",  "mm.adsr1_vco2p",   "mm.adsr1_vco2a",   "mm.adsr1_noisea",
    "mm.adsr2_vco1p",   "mm.adsr2_vco1a",  "mm.adsr2_vco2p",   "mm.adsr2_vco2a",   "mm.adsr2_noisea",
    "mm.lfo1_vco1p",    "mm.lfo1_vco1a",   "mm.lfo1_vco2p",    "mm.lfo1_vco2a",    "mm.lfo1_noisea",
    "mm.lfo2_vco1p",    "mm.lfo2_vco1a",   "mm.lfo2_vco2p",    "mm.lfo2_vco2a",    "mm.lfo2_noisea",
    "vco1.tuning",      "vco1.mod_depth",  "vco1.initial_phase",
    "vco2.tuning",      "vco2.mod_depth",  "vco2.initial_phase", "vco2.shape",
]
assert len(_PARAM_NAMES) == 76

_KB_IDX_F0  = 10
_KB_IDX_DUR = 11


class TorchSynth(Synth):
    """
    Wraps TorchSynthDifferentiable for sensitivity analysis.

    Accepts 76 normalized synthesis parameters. MIDI keyboard values are
    inserted at tensor positions [10] and [11] automatically.

    Args:
        midi_file:   Path to MIDI file (provides note pitch and duration).
        sample_rate: Audio sample rate in Hz (default 48000).
        duration_sec: Clip length in seconds (default 3.0).
        device:      Torch device string, e.g. 'cuda' or 'cpu'.
    """

    def __init__(self, midi_file: str, sample_rate: int = 48000,
                 duration_sec: float = 3.0, device: str = "cpu") -> None:
        super().__init__(midi_file, sample_rate, duration_sec)
        self._device = torch.device(device)
        from torchsynth_differentiable import TorchSynthDifferentiable
        self._synth = TorchSynthDifferentiable(
            config={"audio_processing": {"sample_rate": sample_rate}},
            sample_rate=sample_rate,
            buffer_size_seconds=duration_sec,
        ).to(self._device).eval()
        for p in self._synth.parameters():
            p.requires_grad_(False)
        self._f0_decoded, self._dur_decoded = _check_keyboard(self.midi_note,
                                                              self.midi_duration)

    def describe(self) -> str:
        """One header line for the run logs: the keyboard note and length as
        the synth decodes them from the inserted values."""
        return (f"keyboard note {self._f0_decoded:.3f}, note length "
                f"{self._dur_decoded:.4f} s (decoded back from the synth's own "
                f"parameter ranges)")

    # ── Abstract implementation ───────────────────────────────────────────────

    @property
    def n_parameters(self) -> int:
        return 76

    @property
    def parameter_names(self) -> list[str]:
        return _PARAM_NAMES

    @torch.no_grad()
    def render(self, parameters: np.ndarray) -> np.ndarray:
        """Render one audio waveform for a 76-element parameter vector."""
        self.validate_parameters(parameters)
        p78 = _insert_keyboard(parameters, self.midi_note, self.midi_duration)
        t   = torch.tensor(p78[None], dtype=torch.float32, device=self._device)
        out = self._synth(t)  # [1, 1, n_audio]
        return out.squeeze().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def render_batch(self, param_matrix: np.ndarray) -> np.ndarray:
        """GPU-batched rendering.  [N, 76] → [N, n_audio]."""
        N   = len(param_matrix)
        p78 = np.stack([_insert_keyboard(param_matrix[i], self.midi_note,
                                         self.midi_duration) for i in range(N)])
        t   = torch.tensor(p78, dtype=torch.float32, device=self._device)
        out = self._synth(t)   # [N, 1, n_audio]
        return out.squeeze(1).cpu().numpy().astype(np.float32)


# ── Helper ────────────────────────────────────────────────────────────────────

def _to_0to1(value: float, idx: int) -> float:
    """Inverse of the synth's own decoding of parameter `idx`
    (torchsynth_differentiable._from_0to1, non-symmetric case):
    value = lo + (hi - lo) * x**(1/curve)  ->  x = ((value - lo)/(hi - lo))**curve."""
    from torchsynth_differentiable import PARAM_RANGES
    lo, hi, curve, symmetric = PARAM_RANGES[idx]
    if symmetric:
        raise ValueError(f"parameter {idx} is symmetric; no inverse implemented")
    return float(((value - lo) / (hi - lo)) ** curve)


def _insert_keyboard(p76: np.ndarray, midi_note: int,
                     midi_duration: float) -> np.ndarray:
    """Insert normalized MIDI keyboard values at indices 10–11.

    Both values are encoded with the synth's own range and curve: the synth
    decodes the duration as 0.01 + 3.99 * x**2 (curve 0.5), so a linear
    encoding (duration / 4) would shorten the 1.0 s note to 0.259 s. The
    pitch (curve 1, range 0-127) is note / 127."""
    p = p76.tolist()
    p.insert(_KB_IDX_F0,  _to_0to1(float(midi_note), _KB_IDX_F0))
    p.insert(_KB_IDX_DUR, _to_0to1(float(midi_duration), _KB_IDX_DUR))
    return np.array(p, dtype=np.float32)


def _check_keyboard(midi_note: int, midi_duration: float) -> tuple[float, float]:
    """Decode the inserted keyboard values with the synth's own decoder and
    fail loudly unless they give back the trigger note and length."""
    from torchsynth_differentiable import _decode
    p78 = _insert_keyboard(np.full(76, 0.5, np.float32), midi_note, midi_duration)
    t = torch.tensor(p78[None], dtype=torch.float32)
    f0 = float(_decode(t, _KB_IDX_F0))
    dur = float(_decode(t, _KB_IDX_DUR))
    if abs(f0 - midi_note) > 1e-3 or abs(dur - midi_duration) > 1e-4:
        raise RuntimeError(f"TorchSynth keyboard decodes to note {f0:.4f}, "
                           f"{dur:.5f} s; expected {midi_note}, {midi_duration} s")
    return f0, dur
