"""
torchsynth_differentiable.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━
A fully-differentiable re-implementation of TorchSynth's Voice synthesizer.

Background
──────────
TorchSynth v1.0.2 cannot propagate audio gradients back to pred_params because
_set_params() assigns parameter values via `.data =`, which breaks PyTorch's
autograd graph.  Discussion #457 on the TorchSynth GitHub confirms this is a
fundamental design limitation — the synth was built for dataset generation, not
for learning through audio loss.

Solution
────────
This module accepts `params [B, 78]` directly and pipes each parameter slice
through the DSP chain as live tensors — no .data= assignment, no internal
nn.Parameters, no side channels.  Gradients flow from:

    audio_loss → audio output → every DSP op → pred_params → encoder / flow_matcher

Signal chain (matches TorchSynth Voice exactly):
    keyboard → 6× ADSR → 2× LFO → ModulationMixer (4→5) →
    SineVCO + SquareSawVCO + Noise → VCA → AudioMixer

Parameter layout (78 values in [0,1], matching Voice.get_parameters() order)
──────────────────────────────────────────────────────────────────────────────
get_parameters() sorts modules alphabetically, then iterates parameters within
each module in insertion order.  This is DIFFERENT from self.parameters() which
follows registration order.  The layout below matches the sorted order used by
DDSPSynth._set_params():

  [0–4]   adsr_1           attack, decay, sustain, release, alpha
  [5–9]   adsr_2           attack, decay, sustain, release, alpha
  [10]    keyboard         midi_f0      [0, 127],  curve 1.0
  [11]    keyboard         duration     [0.01, 4.0], curve 0.5
  [12–19] lfo_1            frequency, mod_depth, initial_phase, sin, tri, saw, rsaw, sqr
  [20–24] lfo_1_amp_adsr   attack, decay, sustain, release, alpha
  [25–29] lfo_1_rate_adsr  attack, decay, sustain, release, alpha
  [30–37] lfo_2            frequency, mod_depth, initial_phase, sin, tri, saw, rsaw, sqr
  [38–42] lfo_2_amp_adsr   attack, decay, sustain, release, alpha
  [43–47] lfo_2_rate_adsr  attack, decay, sustain, release, alpha
  [48–50] mixer            vco_1, vco_2, noise
  [51–55] mod_matrix       adsr_1 → (vco_1_pitch, vco_1_amp, vco_2_pitch, vco_2_amp, noise_amp)
  [56–60] mod_matrix       adsr_2 → (vco_1_pitch, vco_1_amp, vco_2_pitch, vco_2_amp, noise_amp)
  [61–65] mod_matrix       lfo_1  → (vco_1_pitch, vco_1_amp, vco_2_pitch, vco_2_amp, noise_amp)
  [66–70] mod_matrix       lfo_2  → (vco_1_pitch, vco_1_amp, vco_2_pitch, vco_2_amp, noise_amp)
  [71–73] vco_1            tuning, mod_depth, initial_phase
  [74–77] vco_2            tuning, mod_depth, initial_phase, shape

DSP reference: torchsynth/torchsynth — module.py and synth.py (Voice class)
Discussion:    https://github.com/torchsynth/torchsynth/discussions/457
"""

from __future__ import annotations
import math
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ─────────────────────────────────────────────────────────────────────────────
# Base class
# ─────────────────────────────────────────────────────────────────────────────

class BaseSynth(nn.Module):
    """
    Abstract base class of TorchSynthDifferentiable (below).

    Subclasses must implement forward(params) → audio.

    Input:  params [B, param_dim]  — all values clamped to [0, 1]
    Output: audio  [B, T]          — mono waveform, sample_rate Hz
    """

    param_dim: int = 0

    # Whether audio gradients can flow back through this synth. Default
    # False; TorchSynthDifferentiable sets it to True.
    is_differentiable: bool = False

    def forward(self, params: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


# ─────────────────────────────────────────────────────────────────────────────
# Numerical safety
# ─────────────────────────────────────────────────────────────────────────────

_EPS = 1e-7          # used in log/div operations to avoid NaN
_LFO_EXP = math.e   # exponent for LFO soft-mode selection (matches TorchSynth)


# ─────────────────────────────────────────────────────────────────────────────
# Parameter ranges — exactly matching TorchSynth's ModuleParameterRange values
# Layout follows Voice.get_parameters() alphabetical module ordering
# ─────────────────────────────────────────────────────────────────────────────

_PI = math.pi

# ADSR: attack, decay, sustain, release, alpha
_ADSR = [
    (0.0,   2.0, 0.5, False),   # attack
    (0.0,   2.0, 0.5, False),   # decay
    (0.0,   1.0, 1.0, False),   # sustain
    (0.0,   5.0, 0.5, False),   # release
    (0.1,   6.0, 1.0, False),   # alpha
]

# Keyboard
_KB = [
    (0.0,    127.0, 1.0,  False),   # midi_f0
    (0.01,   4.0,   0.5,  False),   # duration (note-on seconds)
]

# LFO: frequency, mod_depth (symmetric), initial_phase, sin, tri, saw, rsaw, sqr
_LFO = [
    (0.0,   20.0,  0.25, False),   # frequency
    (-10.0, 20.0,  0.5,  True),    # mod_depth (symmetric)
    (-_PI,  _PI,   1.0,  False),   # initial_phase
    (0.0,   1.0,   1.0,  False),   # sin weight
    (0.0,   1.0,   1.0,  False),   # tri weight
    (0.0,   1.0,   1.0,  False),   # saw weight
    (0.0,   1.0,   1.0,  False),   # rsaw weight
    (0.0,   1.0,   1.0,  False),   # sqr weight
]

# Mixer: vco_1 (curve 1.0), vco_2 (curve 1.0), noise (curve 0.025)
_MIXER = [
    (0.0, 1.0, 1.0,   False),
    (0.0, 1.0, 1.0,   False),
    (0.0, 1.0, 0.025, False),
]

# ModulationMixer: 4 inputs × 5 outputs = 20 params, all (0,1, curve=0.5)
_MM = [(0.0, 1.0, 0.5, False)] * 20

# VCO1 (SineVCO): tuning, mod_depth (symmetric), initial_phase
_VCO1 = [
    (-24.0, 24.0,  1.0, False),
    (-96.0, 96.0,  0.2, True),   # mod_depth symmetric
    (-_PI,  _PI,   1.0, False),
]

# VCO2 (SquareSawVCO): tuning, mod_depth (symmetric), initial_phase, shape
_VCO2 = [
    (-24.0, 24.0,  1.0, False),
    (-96.0, 96.0,  0.2, True),
    (-_PI,  _PI,   1.0, False),
    (0.0,   1.0,   1.0, False),  # shape: 0=square, 1=saw
]

# Full 78-parameter layout in get_parameters() alphabetical order
PARAM_RANGES: tuple = tuple(
    _ADSR           # [0–4]   adsr_1
    + _ADSR         # [5–9]   adsr_2
    + _KB           # [10–11] keyboard
    + _LFO          # [12–19] lfo_1
    + _ADSR         # [20–24] lfo_1_amp_adsr
    + _ADSR         # [25–29] lfo_1_rate_adsr
    + _LFO          # [30–37] lfo_2
    + _ADSR         # [38–42] lfo_2_amp_adsr
    + _ADSR         # [43–47] lfo_2_rate_adsr
    + _MIXER        # [48–50] mixer
    + _MM           # [51–70] mod_matrix (20 params)
    + _VCO1         # [71–73] vco_1
    + _VCO2         # [74–77] vco_2
)

assert len(PARAM_RANGES) == 78, f"Expected 78 params, got {len(PARAM_RANGES)}"

# Named parameter slice indices for readability
_I = {
    "adsr1":      slice(0,  5),
    "adsr2":      slice(5,  10),
    "kb":         slice(10, 12),
    "lfo1":       slice(12, 20),
    "lfo1_amp":   slice(20, 25),
    "lfo1_rate":  slice(25, 30),
    "lfo2":       slice(30, 38),
    "lfo2_amp":   slice(38, 43),
    "lfo2_rate":  slice(43, 48),
    "mixer":      slice(48, 51),
    "mm":         slice(51, 71),
    "vco1":       slice(71, 74),
    "vco2":       slice(74, 78),
}


# ─────────────────────────────────────────────────────────────────────────────
# Pure-function DSP blocks — all differentiable
# ─────────────────────────────────────────────────────────────────────────────

def _from_0to1(x: Tensor, lo: float, hi: float,
               curve: float = 1.0, symmetric: bool = False) -> Tensor:
    """
    Differentiable ModuleParameterRange.from_0to1().
    Converts x ∈ [0,1] to [lo, hi] with optional power curve.

    Non-symmetric (curve ≠ 1):   out = lo + (hi-lo) * x^(1/curve)
    Symmetric    (curve ≠ 1):    scales each half of [0,1] separately

    Matches TorchSynth's from_0to1() exactly, using torch.exp2/log2
    to avoid gradient issues with torch.pow on negative bases.
    """
    if not symmetric:
        if curve != 1.0:
            x = torch.clamp(x, min=_EPS)
            x = torch.exp2(torch.log2(x) / curve)
        return lo + (hi - lo) * x
    else:
        dist = 2.0 * x - 1.0          # maps [0,1] → [-1, 1]
        if curve != 1.0:
            abs_d = torch.clamp(torch.abs(dist), min=_EPS)
            scaled = torch.exp2(torch.log2(abs_d) / curve) * torch.sign(dist)
            dist = torch.where(torch.abs(dist) < _EPS, dist, scaled)
        return lo + (hi - lo) / 2.0 * (dist + 1.0)


def _decode(params: Tensor, idx: int) -> Tensor:
    """Decode one column of the [B,78] params tensor to its natural range."""
    lo, hi, curve, sym = PARAM_RANGES[idx]
    return _from_0to1(params[:, idx], lo, hi, curve, sym)


def _midi_to_hz(midi: Tensor) -> Tensor:
    """Differentiable MIDI → Hz: 440 * 2^((midi-69)/12)."""
    return 440.0 * torch.pow(2.0, (midi - 69.0) / 12.0)


def _adsr_ctrl(
    p_attack:  Tensor,   # [B]
    p_decay:   Tensor,   # [B]
    p_sustain: Tensor,   # [B]
    p_release: Tensor,   # [B]
    p_alpha:   Tensor,   # [B]
    note_dur:  Tensor,   # [B]  note-on duration in seconds
    n_ctrl:    int,
    ctrl_rate: float,
) -> Tensor:
    """
    Compute an ADSR envelope at control rate.

    Mirrors ADSR.output() from torchsynth/module.py exactly:
      - attack  ramp uses eff_attack  = min(attack, note_dur)
      - decay   ramp uses eff_decay   = min(max(note_dur - attack, 0), decay)
      - release ramp starts at note_dur, uses p_release
    All three ramps are shaped by the same alpha exponent and multiplied.

    Returns [B, n_ctrl] in approximately [0, 1].
    """
    t = torch.arange(n_ctrl, dtype=p_attack.dtype, device=p_attack.device)   # [n_ctrl]

    note_s  = (note_dur  * ctrl_rate).unsqueeze(1)   # [B,1] control samples
    alpha   = p_alpha.unsqueeze(1)                    # [B,1]
    sustain = p_sustain.unsqueeze(1)                  # [B,1]

    # Effective attack/decay clamped to note duration (TorchSynth lines 248-250)
    att_s  = (p_attack * ctrl_rate).unsqueeze(1)
    eff_att = torch.minimum(att_s, note_s)

    dec_s  = (p_decay * ctrl_rate).unsqueeze(1)
    eff_dec = torch.minimum(torch.clamp(note_s - att_s, min=0.0), dec_s)

    rel_s  = (p_release * ctrl_rate).unsqueeze(1)

    # ── Attack ramp ───────────────────────────────────────────────────────
    # ramp(eff_att, start=0): ((t + eps) / eff_att + eps).clamp(0,1)^alpha
    att_dur = torch.clamp(eff_att, min=_EPS)
    att = torch.clamp((t + _EPS) / att_dur + _EPS, max=1.0)
    att = torch.pow(att, alpha)

    # ── Decay ramp (inverse, starts at eff_att) ──────────────────────────
    dec_dur = torch.clamp(eff_dec, min=_EPS)
    raw = torch.clamp(t - eff_att, min=0.0)
    raw = torch.clamp((raw + _EPS) / dec_dur + _EPS, max=1.0)
    raw = torch.pow(raw, alpha)
    dec_inv = torch.where(eff_dec > 0.0, 1.0 - raw, raw)
    dec = (1.0 - sustain) * dec_inv + sustain   # scale to sustain level

    # ── Release ramp (inverse, starts at note_dur) ───────────────────────
    rel_dur = torch.clamp(rel_s, min=_EPS)
    raw2 = torch.clamp(t - note_s, min=0.0)
    raw2 = torch.clamp((raw2 + _EPS) / rel_dur + _EPS, max=1.0)
    raw2 = torch.pow(raw2, alpha)
    rel = torch.where(rel_s > 0.0, 1.0 - raw2, raw2)

    return att * dec * rel   # [B, n_ctrl]


def _lfo_ctrl(
    p_freq:      Tensor,   # [B]
    p_mod_depth: Tensor,   # [B]
    p_phase:     Tensor,   # [B]
    p_shapes:    Tensor,   # [B, 5]  raw [0,1] weights for sin/tri/saw/rsaw/sqr
    mod_signal:  Tensor | None,   # [B, n_ctrl] rate modulation or None
    n_ctrl:      int,
    ctrl_rate:   float,
) -> Tensor:
    """
    Compute LFO at control rate.

    Mirrors LFO.output() from torchsynth/module.py:
      - frequency is modulated by mod_signal in Hz
      - argument = cumsum(2π * freq / ctrl_rate) + initial_phase
      - 5 shapes: cos, triangle, saw, reverse-saw, square (all in [0,1])
      - shapes are soft-mixed using power-normalized mode weights (exponent=e)

    Returns [B, n_ctrl] in [0, 1].
    """
    freq = p_freq.unsqueeze(1)   # [B, 1]

    if mod_signal is not None:
        # LFO rate modulation: clamp result ≥ 0
        modulation = p_mod_depth.unsqueeze(1) * mod_signal   # [B, n_ctrl]
        frequency  = torch.clamp(freq + modulation, min=0.0)
    else:
        frequency = freq.expand(-1, n_ctrl)                   # [B, n_ctrl]

    argument = torch.cumsum(2.0 * _PI * frequency / ctrl_rate, dim=1)
    argument = argument + p_phase.unsqueeze(1)

    # ── Five LFO shapes, all in [0, 1] ───────────────────────────────────
    cos = (torch.cos(argument + _PI) + 1.0) / 2.0
    saw = torch.remainder(argument, 2.0 * _PI) / (2.0 * _PI)
    rsaw = 1.0 - saw
    tri = 2.0 * saw
    tri = torch.where(tri > 1.0, 2.0 - tri, tri)
    sqr = (torch.sign(torch.cos(argument + _PI)) + 1.0) / 2.0

    shapes = torch.stack([cos, tri, saw, rsaw, sqr], dim=1)  # [B, 5, n_ctrl]

    # ── Soft mode selection (power normalise, exponent=e) ─────────────────
    mode = torch.pow(torch.clamp(p_shapes, min=_EPS), _LFO_EXP)   # [B, 5]
    mode = mode / (mode.sum(dim=1, keepdim=True) + _EPS)

    # Weighted sum: [B,1,5] @ [B,5,n_ctrl] → [B,1,n_ctrl] → [B,n_ctrl]
    return torch.bmm(mode.unsqueeze(1), shapes).squeeze(1)


def _upsample(ctrl: Tensor, n_audio: int) -> Tensor:
    """
    Linear upsample from control rate to audio rate.
    Mirrors ControlRateUpsample (nn.Upsample, mode='linear', align_corners=True).
    Input: [B, n_ctrl] → Output: [B, n_audio].
    """
    return F.interpolate(
        ctrl.unsqueeze(1), size=n_audio, mode="linear", align_corners=True
    ).squeeze(1)


def _sine_vco(
    midi_f0:    Tensor,         # [B]
    p_tuning:   Tensor,         # [B]
    p_moddepth: Tensor,         # [B]
    p_phase:    Tensor,         # [B]
    mod_signal: Tensor | None,  # [B, n_audio] upsampled pitch mod or None
    sr:         float,
    n_audio:    int,
) -> Tensor:
    """
    SineVCO: cosine oscillator with pitch modulation in MIDI semitone space.

    Mirrors SineVCO / VCO.make_control_as_frequency() from torchsynth/module.py:
      base_midi = midi_f0 + tuning
      if mod: freq = midi_to_hz(clamp(base_midi + mod_depth * mod, 0, 127))
      else:   freq = midi_to_hz(base_midi).expand
      argument = cumsum(2π * freq / sr) + initial_phase
      out = cos(argument)

    Returns [B, n_audio].
    """
    base = (midi_f0 + p_tuning).unsqueeze(1)   # [B, 1]

    if mod_signal is not None:
        ctrl = torch.clamp(base + p_moddepth.unsqueeze(1) * mod_signal, 0.0, 127.0)
        freq = _midi_to_hz(ctrl)               # [B, n_audio]
    else:
        freq = _midi_to_hz(base).expand(-1, n_audio)

    arg = torch.cumsum(2.0 * _PI * freq / sr, dim=1) + p_phase.unsqueeze(1)
    return torch.cos(arg)   # [B, n_audio]


def _squaresaw_vco(
    midi_f0:    Tensor,
    p_tuning:   Tensor,
    p_moddepth: Tensor,
    p_phase:    Tensor,
    p_shape:    Tensor,   # [B]  0=square, 1=saw
    mod_signal: Tensor | None,
    sr:         float,
    n_audio:    int,
) -> Tensor:
    """
    SquareSawVCO: bandlimited square-to-saw oscillator.

    Mirrors SquareSawVCO.oscillator() + partials_constant() from torchsynth:
      partials = 12000 / (max_f0 * log10(max_f0))
      square   = tanh(π * partials * sin(arg) / 2)
      out      = (1 - shape/2) * square * (1 + shape * cos(arg))

    Anti-aliasing: partials constant controls bandwidth based on max reachable pitch.
    Returns [B, n_audio].
    """
    # Partials constant (anti-aliasing) — based on max reachable pitch
    max_mod  = torch.clamp(p_moddepth, min=0.0)
    max_midi = midi_f0 + p_tuning + max_mod
    max_f0   = torch.clamp(_midi_to_hz(max_midi), min=_EPS)
    partials = (12000.0 / (max_f0 * torch.log10(max_f0 + _EPS))).unsqueeze(1)  # [B,1]

    base = (midi_f0 + p_tuning).unsqueeze(1)

    if mod_signal is not None:
        ctrl = torch.clamp(base + p_moddepth.unsqueeze(1) * mod_signal, 0.0, 127.0)
        freq = _midi_to_hz(ctrl)
    else:
        freq = _midi_to_hz(base).expand(-1, n_audio)

    arg   = torch.cumsum(2.0 * _PI * freq / sr, dim=1) + p_phase.unsqueeze(1)
    shape = p_shape.unsqueeze(1)   # [B,1]

    square = torch.tanh(_PI * partials * torch.sin(arg) / 2.0)
    return (1.0 - shape / 2.0) * square * (1.0 + shape * torch.cos(arg))


def _mod_matrix(
    adsr1: Tensor, adsr2: Tensor,
    lfo1:  Tensor, lfo2:  Tensor,
    mix:   Tensor,            # [B, 20] decoded mod-matrix params
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    4→5 modulation mixer.

    Mirrors ModulationMixer.forward() from torchsynth/module.py:
      params [B, 20] → view [B,4,5] → swap → [B,5,4]
      out [B,5,n] = [B,5,4] @ [B,4,n]
    Output order: vco_1_pitch, vco_1_amp, vco_2_pitch, vco_2_amp, noise_amp
    """
    B, n = adsr1.shape
    p = mix.view(B, 4, 5).permute(0, 2, 1)              # [B, 5, 4]
    sigs = torch.stack([adsr1, adsr2, lfo1, lfo2], 1)   # [B, 4, n]
    out  = torch.bmm(p, sigs)                            # [B, 5, n]
    return out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4]


def _audio_mix(
    vco1:  Tensor,
    vco2:  Tensor,
    noise: Tensor,
    mix:   Tensor,   # [B, 3] decoded mixer params
) -> Tensor:
    """
    3-input AudioMixer with clipping normalisation.

    Mirrors AudioMixer.output() + util.normalize_if_clipping():
      out = params @ signals   (weighted sum)
      if max|out| > 1: out /= max|out|
    """
    sigs = torch.stack([vco1, vco2, noise], dim=1)        # [B, 3, n_audio]
    out  = torch.bmm(mix.unsqueeze(1), sigs).squeeze(1)   # [B, n_audio]

    peak = torch.amax(torch.abs(out), dim=1, keepdim=True)   # [B, 1]
    out  = torch.where(peak > 1.0, out / (peak + _EPS), out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# TorchSynthDifferentiable
# ─────────────────────────────────────────────────────────────────────────────

class TorchSynthDifferentiable(BaseSynth):
    """
    Fully-differentiable re-implementation of TorchSynth's Voice synthesizer.

    Unlike DDSPSynth (which wraps the original TorchSynth and uses .data=
    assignment to break the autograd graph), this module performs the entire
    synthesis computation as a sequence of differentiable tensor operations.
    Audio gradients therefore flow back through the DSP chain to pred_params
    and onward to the encoder and flow-matcher.

    The DSP math is taken directly from torchsynth/module.py so that — for
    the same parameter values — the output is as close as possible to the
    original TorchSynth Voice.

    Key design choices
    ──────────────────
    • Parameters are consumed directly from the input tensor (no storage copy).
    • Control-rate signals run at sr/64 then are linearly upsampled to audio rate,
      matching TorchSynth's ControlRateUpsample behaviour.
    • Noise is pre-generated once in __init__ (seed=13, matching TorchSynth) and
      stored as a non-learnable buffer.  It does not contribute gradients.
    • forward() IS the differentiable path — forward_with_grad() is an alias.

    Args:
        config:               Full model config dict.
                              Reads audio_processing.sample_rate (default 48000).
        sample_rate:          Audio sample rate in Hz (overrides config if given).
        buffer_size_seconds:  Clip duration in seconds (default 3.0).
        noise_seed:           RNG seed for white noise (default 13).
    """

    is_differentiable: bool = True
    param_dim: int = 78

    def __init__(
        self,
        config:               Dict[str, Any],
        sample_rate:          int   = 48000,
        buffer_size_seconds:  float = 3.0,
        noise_seed:           int   = 13,
    ):
        super().__init__()

        self.sr        = int(config.get("audio_processing", {}).get("sample_rate", sample_rate))
        self.dur       = float(buffer_size_seconds)
        self.n_audio   = int(self.sr * self.dur)
        # Control rate: sr / 64 (TorchSynth default SynthConfig divides by 64)
        self.ctrl_rate = self.sr / 64.0
        self.n_ctrl    = int(self.n_audio / 64)

        # ── Pre-generate white noise (matches TorchSynth Noise seed=13) ─────
        gen   = torch.Generator().manual_seed(noise_seed)
        noise = torch.empty(1, self.n_audio).uniform_(-1.0, 1.0, generator=gen)
        self.register_buffer("_noise", noise)   # [1, n_audio]

        # ── Linear upsample layer (reused every forward, no parameters) ──────
        self._up = nn.Upsample(size=self.n_audio, mode="linear", align_corners=True)

    # ── Public interface ──────────────────────────────────────────────────────

    def forward(self, params: Tensor) -> Tensor:
        """
        Synthesize audio from a [B, 78] parameter tensor.

        Gradients flow through every DSP operation back to params,
        enabling audio loss to train the encoder and flow-matcher.

        Args:
            params: [B, 78] float tensor with values in [0, 1].

        Returns:
            audio: [B, 1, n_audio] float tensor.
        """
        B   = params.shape[0]
        dev = params.device

        # ── Decode all 78 parameters to natural ranges ────────────────────
        # (this is the functional equivalent of ModuleParameterRange.from_0to1)
        p = [_decode(params, i) for i in range(78)]

        # Convenience aliases matching TorchSynth module naming
        # adsr_1 [0–4]
        adsr1_att, adsr1_dec, adsr1_sus, adsr1_rel, adsr1_alp = p[0], p[1], p[2], p[3], p[4]
        # adsr_2 [5–9]
        adsr2_att, adsr2_dec, adsr2_sus, adsr2_rel, adsr2_alp = p[5], p[6], p[7], p[8], p[9]
        # keyboard [10–11]
        midi_f0   = p[10]
        note_dur  = p[11]
        # lfo_1 [12–19]
        lfo1_freq, lfo1_md, lfo1_ph = p[12], p[13], p[14]
        lfo1_shapes = torch.stack([p[15], p[16], p[17], p[18], p[19]], dim=1)  # [B,5]
        # lfo_1_amp_adsr [20–24]
        l1a_att, l1a_dec, l1a_sus, l1a_rel, l1a_alp = p[20], p[21], p[22], p[23], p[24]
        # lfo_1_rate_adsr [25–29]
        l1r_att, l1r_dec, l1r_sus, l1r_rel, l1r_alp = p[25], p[26], p[27], p[28], p[29]
        # lfo_2 [30–37]
        lfo2_freq, lfo2_md, lfo2_ph = p[30], p[31], p[32]
        lfo2_shapes = torch.stack([p[33], p[34], p[35], p[36], p[37]], dim=1)
        # lfo_2_amp_adsr [38–42]
        l2a_att, l2a_dec, l2a_sus, l2a_rel, l2a_alp = p[38], p[39], p[40], p[41], p[42]
        # lfo_2_rate_adsr [43–47]
        l2r_att, l2r_dec, l2r_sus, l2r_rel, l2r_alp = p[43], p[44], p[45], p[46], p[47]
        # mixer [48–50]
        mix_levels = torch.stack([p[48], p[49], p[50]], dim=1)  # [B,3]
        # mod_matrix [51–70]
        mm = torch.stack([p[51 + i] for i in range(20)], dim=1)  # [B,20]
        # vco_1 [71–73]
        vco1_tuning, vco1_md, vco1_ph = p[71], p[72], p[73]
        # vco_2 [74–77]
        vco2_tuning, vco2_md, vco2_ph, vco2_shape = p[74], p[75], p[76], p[77]

        # ── Control-rate ADSRs ────────────────────────────────────────────
        def adsr(att, dec, sus, rel, alp):
            return _adsr_ctrl(att, dec, sus, rel, alp,
                              note_dur, self.n_ctrl, self.ctrl_rate)

        adsr1_env  = adsr(adsr1_att, adsr1_dec, adsr1_sus, adsr1_rel, adsr1_alp)
        adsr2_env  = adsr(adsr2_att, adsr2_dec, adsr2_sus, adsr2_rel, adsr2_alp)
        lfo1_amp_e = adsr(l1a_att, l1a_dec, l1a_sus, l1a_rel, l1a_alp)
        lfo1_rate_e = adsr(l1r_att, l1r_dec, l1r_sus, l1r_rel, l1r_alp)
        lfo2_amp_e = adsr(l2a_att, l2a_dec, l2a_sus, l2a_rel, l2a_alp)
        lfo2_rate_e = adsr(l2r_att, l2r_dec, l2r_sus, l2r_rel, l2r_alp)

        # ── Control-rate LFOs (rate-modulated then amplitude-shaped) ──────
        lfo1_sig = _lfo_ctrl(lfo1_freq, lfo1_md, lfo1_ph, lfo1_shapes,
                             lfo1_rate_e, self.n_ctrl, self.ctrl_rate)
        lfo1_sig = lfo1_sig * lfo1_amp_e   # ControlRateVCA

        lfo2_sig = _lfo_ctrl(lfo2_freq, lfo2_md, lfo2_ph, lfo2_shapes,
                             lfo2_rate_e, self.n_ctrl, self.ctrl_rate)
        lfo2_sig = lfo2_sig * lfo2_amp_e

        # ── Modulation matrix: (adsr1, adsr2, lfo1, lfo2) → 5 channels ───
        vco1_p, vco1_a, vco2_p, vco2_a, noise_a = _mod_matrix(
            adsr1_env, adsr2_env, lfo1_sig, lfo2_sig, mm
        )

        # ── Upsample all control signals to audio rate ────────────────────
        def up(x):
            return self._up(x.unsqueeze(1)).squeeze(1)

        vco1_pitch = up(vco1_p)
        vco1_amp   = up(vco1_a)
        vco2_pitch = up(vco2_p)
        vco2_amp   = up(vco2_a)
        noise_amp  = up(noise_a)

        # ── VCO 1: SineVCO ────────────────────────────────────────────────
        vco1_out = _sine_vco(
            midi_f0, vco1_tuning, vco1_md, vco1_ph,
            vco1_pitch, self.sr, self.n_audio,
        ) * vco1_amp   # VCA

        # ── VCO 2: SquareSawVCO ───────────────────────────────────────────
        vco2_out = _squaresaw_vco(
            midi_f0, vco2_tuning, vco2_md, vco2_ph, vco2_shape,
            vco2_pitch, self.sr, self.n_audio,
        ) * vco2_amp   # VCA

        # ── Noise (pre-computed, broadcast to batch, amplitude-shaped) ────
        noise_out = self._noise.expand(B, -1).to(dev) * noise_amp   # [B, n_audio]

        # ── AudioMixer + normalise-if-clipping ────────────────────────────
        audio = _audio_mix(vco1_out, vco2_out, noise_out, mix_levels)  # [B, n_audio]

        return audio.unsqueeze(1)   # [B, 1, n_audio]

    def forward_with_grad(self, params: Tensor) -> Tensor:
        """
        Alias for forward() — both paths are fully differentiable.

        Called by Trainer when synth.is_differentiable=True.  Unlike DDSPSynth
        where forward_with_grad() is a no-op (gradient chain already broken),
        here it is truly equivalent because forward() itself maintains the graph.
        """
        return self.forward(params)
