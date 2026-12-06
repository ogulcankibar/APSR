# -*- coding: utf-8 -*-
"""
param_ranges.py
---------------
Physical range, mapping and value at the anchor (p = 0.5) of every parameter
of the five wrappers.

Each wrapper maps a normalised value p in [0, 1] to its control. The table
below records that mapping as the wrapper code implements it (checked against
`synths/*.py`):

  * TorchSynth rows are DERIVED from the synthesizer's own table
    (`torchsynth_differentiable.PARAM_RANGES`: lo, hi, curve, symmetric);
  * FluidSynth generator rows are DERIVED from the wrapper's `_GEN_MAP`
    spans (offset = (p - 0.5) * span on the preset's own value);
  * Pyo, Pedalboard and Csound rows are written from the inline formulas of
    each wrapper's `render()`.

Parameters that share a mapping share a row; an identifier pattern with
braces lists them (`osc{1,2}.wave` = `osc1.wave`, `osc2.wave`). `check()`
verifies that the rows cover every wrapper parameter exactly once, that the
"not connected" and "pinned" rows match `conditioning.py`, and that every
derived row is consistent with its source table.

Used by 09_parameter_reference.py (PARAMETERS.md columns and the
supplementary tables `results_v2/parameter_ranges.tex`). Text uses Unicode
(en dash, minus, superscripts); 09 converts it to LaTeX.
"""

from __future__ import annotations

import itertools
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NC_NOTE = "not connected to the sound; excluded"
PIN_NOTE = "pinned; excluded"


@dataclass(frozen=True)
class Row:
    ids: str          # identifier pattern with brace alternatives
    function: str     # what the control does
    range: str        # physical range with unit
    mapping: str      # how p in [0, 1] reaches that range
    anchor: str       # value at p = 0.5
    note: str = ""    # NC_NOTE / PIN_NOTE / ""


# ── number formatting ──────────────────────────────────────────────────────────

def num(x: float, sig: int = 4) -> str:
    """Up to `sig` significant digits, no trailing zeros, Unicode minus,
    thin space as thousands separator."""
    if x == 0:
        return "0"
    s = str(int(x)) if float(x).is_integer() and abs(x) < 1e12 else f"{x:.{sig}g}"
    if "e" in s:
        m, e = s.split("e")
        return f"{m}·10{_sup(str(int(e)))}".replace("-", "−")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    neg = s.startswith("-")
    s = s.lstrip("-")
    ip, _, fp = s.partition(".")
    if len(ip) > 4:
        ip = f"{int(ip):,}".replace(",", " ")
    s = ip + ("." + fp if fp else "")
    return ("−" if neg else "") + s


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _sup(s: str) -> str:
    return s.translate(_SUP)


def _u(unit: str) -> str:
    return f" {unit}" if unit else ""


def lin(lo: float, hi: float, unit: str = "", floor: float | None = None) -> tuple[str, str, str]:
    """Linear map lo + (hi - lo) p."""
    rng = f"±{num(hi)}{_u(unit)}" if lo == -hi else f"{num(lo)}–{num(hi)}{_u(unit)}"
    mp = "linear" if floor is None else f"linear, ≥ {floor}"
    return rng, mp, f"{num((lo + hi) / 2)}{_u(unit)}"


def logmap(lo: float, hi: float, unit: str) -> tuple[str, str, str]:
    """Exponential map lo (hi/lo)^p; anchor = geometric centre."""
    return f"{num(lo)}–{num(hi)}{_u(unit)}", "logarithmic", f"{num(math.sqrt(lo * hi))}{_u(unit)}"


def nc(ids: str, function: str) -> Row:
    return Row(ids, function, "—", "—", "—", NC_NOTE)


def expand(pattern: str) -> list[str]:
    """Brace expansion: 'osc{1,2}.wave' -> ['osc1.wave', 'osc2.wave']."""
    parts = re.split(r"(\{[^}]*\})", pattern)
    choices = [p[1:-1].split(",") if p.startswith("{") else [p] for p in parts]
    return ["".join(c) for c in itertools.product(*choices)]


# ── Pyo (pyo_synth.render) ────────────────────────────────────────────────────

def _pyo() -> list[Row]:
    return [
        Row("osc{1,2}.wave", "oscillator waveform, sine → sawtooth blend", *lin(0, 1)),
        Row("osc{1,2}.amplitude", "oscillator amplitude", *lin(0, 0.8)),
        Row("osc{1,2}.detune_c", "coarse detune", *lin(-12, 12, "st")),
        Row("osc{1,2}.detune_f", "fine detune", *lin(-1, 1, "st")),
        Row("osc{1,2}.octave", "octave shift", "−2 to +2 oct",
            "5 steps (rounded at 0.125, 0.375, 0.625, 0.875)", "0 oct"),
        Row("mix.osc{1,2}", "oscillator level in the mix", *lin(0, 1)),
        Row("mix.noise", "noise level", *lin(0, 0.5)),
        Row("{amp,mod}.{attack,decay}", "envelope attack and decay time", *lin(0, 2, "s", floor="2 ms")),
        Row("{amp,mod}.sustain", "envelope sustain level", *lin(0, 1)),
        Row("{amp,mod}.release", "envelope release time; the amplifier release also shortens the note",
            *lin(0, 5, "s", floor="2 ms")),
        nc("amp.alpha", "amplifier-envelope curvature"),
        Row("{mod.depth,flt.env_depth}", "modulation envelope → cutoff (the two depths add)",
            *lin(0, 4000, "Hz")),
        Row("flt.cutoff", "filter cutoff", *logmap(200, 8000, "Hz")),
        Row("flt.resonance", "low-pass resonance r; high-pass Q = max(20 r, 0.5)",
            "0–0.9 (Q 0.5–18)", "linear", "0.45 (Q 9)"),
        Row("flt.type", "filter type: Moog low-pass or biquad high-pass", "LP, HP",
            "2 steps (HP from 0.5)", "HP"),
        nc("flt.lfo2_depth", "duplicate LFO-2 cutoff depth"),
        Row("flt.key_follow", "key follow k: cutoff offset k (f₀ − 440 Hz)", *lin(0, 1)),
        Row("lfo{1,2}.rate", "LFO rate", *lin(0.1, 20, "Hz")),
        Row("lfo1.pitch_depth", "LFO 1 → pitch, peak to peak", *lin(0, 4, "st")),
        Row("lfo1.amp_depth", "LFO 1 → amplitude", *lin(0, 0.5)),
        Row("lfo{1,2}.wave", "LFO waveform: saw up, saw down, square, triangle", "4 shapes",
            "4 steps (at 0.251, 0.501, 0.752)", "saw down"),
        Row("lfo{1,2}.delay", "LFO onset delay", *lin(0, 2, "s")),
        Row("lfo2.flt_depth", "LFO 2 → cutoff", *lin(0, 2000, "Hz")),
        Row("rev.{size,damp}", "reverb room size and damping", *lin(0, 1)),
        Row("rev.level", "reverb wet level", *lin(0, 0.7)),
        nc("rev.pre_delay", "reverb pre-delay"),
        nc("cho.rate", "chorus rate"),
        Row("cho.depth", "chorus depth", *lin(0, 0.5)),
        Row("cho.mix", "chorus wet/dry balance", *lin(0, 1)),
        Row("cho.feedback", "chorus feedback", *lin(0, 0.8)),
        Row("del.time", "delay time", *lin(0.01, 1, "s")),
        Row("del.feedback", "delay feedback", *lin(0, 0.9)),
        Row("del.mix", "delay wet/dry balance", *lin(0, 1)),
        nc("del.filter", "delay feedback filter"),
        Row("dist.drive", "distortion drive", *lin(0, 0.95)),
        Row("dist.slope", "distortion slope", *lin(0, 1)),
        Row("dist.mix", "distortion wet/dry balance", *lin(0, 1)),
        Row("dist.input_gain", "gain before the distortion", *lin(0.1, 4, "×")),
        Row("master.volume", "master volume (scales the amplifier envelope)", *lin(0.1, 1)),
        Row("master.tune", "master tune", *lin(-12, 12, "st")),
    ]


# ── Pedalboard (pedalboard_synth.render) ──────────────────────────────────────

def _pedalboard() -> list[Row]:
    return [
        Row("osc{1,2}.wave", "oscillator waveform, sine → sawtooth blend", *lin(0, 1)),
        Row("osc{1,2}.amplitude", "oscillator amplitude", *lin(0, 0.8)),
        Row("osc{1,2}.detune_c", "coarse detune", *lin(-12, 12, "st")),
        Row("osc{1,2}.detune_f", "fine detune", *lin(-1, 1, "st")),
        Row("osc{1,2}.octave", "octave shift", "−2 to +2 oct",
            "5 steps (rounded at 0.125, 0.375, 0.625, 0.875)", "0 oct"),
        Row("mix.osc{1,2}", "oscillator level in the mix", *lin(0, 1)),
        Row("mix.noise", "noise level", *lin(0, 0.5)),
        Row("{amp,mod}.{attack,decay}", "envelope attack and decay time", *lin(0, 2, "s", floor="1 ms")),
        Row("{amp,mod}.sustain", "envelope sustain level", *lin(0, 1)),
        Row("{amp,mod}.release", "envelope release time; the amplifier release also shortens the note",
            *lin(0, 5, "s", floor="1 ms")),
        Row("amp.alpha", "amplifier attack curvature α (attack ramp to the power 1/α)", *lin(0.1, 6)),
        Row("{mod.depth,flt.env_depth}", "modulation envelope → cutoff (the two depths add)",
            *lin(0, 4000, "Hz")),
        Row("flt.cutoff", "ladder-filter cutoff (time average of the modulated cutoff)",
            *logmap(200, 8000, "Hz")),
        Row("flt.resonance", "ladder-filter resonance r (drive 1 + 2 r)", *lin(0, 0.9)),
        Row("flt.mode", "ladder-filter mode: LP12, LP24, HP12, HP24, BP24", "5 modes",
            "5 steps (at 0.2, 0.4, 0.6, 0.8)", "HP12"),
        Row("flt.lfo2_depth", "LFO 2 → cutoff", *lin(0, 2000, "Hz")),
        nc("lfo2.flt_depth", "duplicate LFO-2 cutoff depth"),
        Row("flt.key_follow", "key follow k: cutoff offset k (f₀ − 440 Hz)", *lin(0, 1)),
        Row("lfo{1,2}.rate", "LFO rate", *lin(0.1, 20, "Hz")),
        Row("lfo1.pitch_depth", "LFO 1 → pitch, peak to peak", *lin(0, 4, "st")),
        Row("lfo1.amp_depth", "LFO 1 → amplitude", *lin(0, 0.5)),
        Row("lfo{1,2}.wave", "LFO waveform: sine, saw, square, triangle", "4 shapes",
            "4 steps (at 0.33, 0.66, 0.83)", "saw"),
        Row("lfo{1,2}.delay", "LFO onset delay", *lin(0, 2, "s")),
        Row("rev.{room_size,damp,width}", "reverb room size, damping and width", *lin(0, 1)),
        Row("rev.wet", "reverb wet level (dry level 1 − wet)", *lin(0, 0.7)),
        Row("cho.rate", "chorus rate", *lin(0.1, 10, "Hz")),
        Row("cho.{depth,mix}", "chorus depth and wet/dry balance", *lin(0, 1)),
        Row("cho.centre_delay", "chorus centre delay", *lin(1, 30, "ms")),
        Row("del.time", "delay time", *lin(0.01, 1, "s")),
        Row("del.feedback", "delay feedback", *lin(0, 0.9)),
        Row("del.mix", "delay wet/dry balance", *lin(0, 1)),
        Row("del.filter_hz", "low-pass filter before the delay", *lin(100, 8000, "Hz")),
        Row("dist.drive_db", "distortion drive", *lin(0, 40, "dB")),
        Row("dist.tone", "low-pass filter after the distortion", *lin(500, 8000, "Hz")),
        Row("dist.mix", "distortion wet/dry balance", *lin(0, 1)),
        Row("master.volume", "master volume", *lin(0.1, 1)),
        Row("master.tune", "master tune", *lin(-12, 12, "st")),
        Row("master.phaser_mix", "phaser wet level (phaser off below 0.01)", *lin(0, 0.8)),
    ]


# ── Csound (csound_synth.render + CSD template) ───────────────────────────────

def _csound() -> list[Row]:
    return [
        Row("osc{1,2}.wave", "oscillator waveform, sine → sawtooth blend", *lin(0, 1)),
        Row("osc{1,2}.amplitude", "oscillator amplitude", *lin(0, 1)),
        Row("osc{1,2}.detune_c", "coarse detune", *lin(-12, 12, "st")),
        Row("osc{1,2}.detune_f", "fine detune", *lin(-1, 1, "st")),
        Row("osc{1,2}.octave", "octave shift", "−2 to +2 oct",
            "5 steps (rounded at 0.125, 0.375, 0.625, 0.875)", "0 oct"),
        Row("mix.osc{1,2}", "oscillator level in the mix", *lin(0, 1)),
        Row("mix.noise", "noise level", *lin(0, 0.5)),
        Row("{amp,mod}.{attack,decay}", "envelope attack and decay time", *lin(0, 2, "s", floor="1 ms")),
        Row("{amp,mod}.sustain", "envelope sustain level", *lin(0, 1)),
        Row("{amp,mod}.release", "envelope release time (acts only at the end of the score event, "
            "after the clip)", *lin(0, 5, "s", floor="1 ms")),
        nc("amp.alpha", "amplifier-envelope curvature"),
        nc("mod.depth", "modulation-envelope depth"),
        Row("flt.cutoff", "filter cutoff", *logmap(200, 8000, "Hz")),
        Row("flt.resonance", "resonance of the low-pass branch only", "0–0.89",
            "linear, capped at 0.89", "0.45"),
        Row("flt.type", "filter type: low-pass (moogvcf2) or Butterworth high-pass", "LP, HP",
            "2 steps (HP from 0.5)", "HP"),
        Row("flt.env_depth", "modulation envelope → cutoff", *lin(0, 4000, "Hz")),
        Row("flt.lfo2_depth", "LFO 2 → cutoff", *lin(0, 2000, "Hz")),
        nc("lfo2.flt_depth", "duplicate LFO-2 cutoff depth"),
        Row("flt.key_follow", "key follow k: cutoff offset k (f₀ − 440 Hz)", *lin(0, 1)),
        Row("lfo{1,2}.rate", "LFO rate", *lin(0.1, 20, "Hz")),
        Row("lfo1.pitch_depth", "LFO 1 → pitch, peak deviation ±d", *lin(0, 4, "st")),
        Row("lfo1.amp_depth", "LFO 1 → amplitude", *lin(0, 0.5)),
        Row("lfo{1,2}.wave", "LFO waveform: sine or triangle", "2 shapes",
            "2 steps (Csound round(); triangle above 0.5)", "sine"),
        Row("lfo2.delay", "LFO 2 onset delay", *lin(0, 2, "s")),
        Row("rev.time", "reverb time", *lin(0.1, 10, "s")),
        Row("rev.level", "reverb wet level (dry level 1 − wet)", *lin(0, 0.7)),
        nc("rev.damp", "reverb damping"),
        Row("cho.rate", "chorus rate", *lin(0.1, 10, "Hz")),
        Row("cho.depth", "chorus delay modulation, ±d around 20 ms", *lin(0, 0.08, "ms")),
        Row("cho.mix", "chorus wet/dry balance", *lin(0, 1)),
        Row("del.time", "delay time", *lin(0.01, 1, "s")),
        Row("del.feedback", "delay feedback", *lin(0, 0.9)),
        Row("del.mix", "delay wet/dry balance", *lin(0, 1)),
        Row("dist.drive", "distortion drive d (pre-gain 1 + 20 d)", *lin(0, 0.95)),
        Row("dist.tone", "low-pass filter after the distortion", *lin(500, 8000, "Hz")),
        Row("dist.mix", "distortion wet/dry balance", *lin(0, 1)),
        Row("master.volume", "master volume", *lin(0.1, 1)),
        Row("master.tune", "master tune", *lin(-12, 12, "st")),
        Row("master.lfo3_rate", "rate of LFO 3 (sine tremolo, depth 0.1)", *lin(0.1, 8, "Hz")),
    ]


# ── TorchSynth (derived from torchsynth_differentiable.PARAM_RANGES) ──────────

_TS_ENVS = "{adsr1,adsr2,lfo1_amp,lfo1_rate,lfo2_amp,lfo2_rate}"
_TS_GROUPS = [   # (pattern, function, unit)
    (f"{_TS_ENVS}.attack", "envelope attack time", "s"),
    (f"{_TS_ENVS}.decay", "envelope decay time", "s"),
    (f"{_TS_ENVS}.sustain", "envelope sustain level", ""),
    (f"{_TS_ENVS}.release", "envelope release time", "s"),
    (f"{_TS_ENVS}.alpha", "envelope curvature", ""),
    ("lfo{1,2}.frequency", "LFO rate", "Hz"),
    ("lfo{1,2}.mod_depth", "LFO rate modulation by its rate envelope", "Hz"),
    ("lfo{1,2}.initial_phase", "LFO start phase", "rad"),
    ("lfo{1,2}.{sin,tri,saw,rsaw,sqr}", "LFO waveform weights: sine, triangle, saw, reverse saw, "
     "square", ""),
    ("mixer.vco{1,2}", "oscillator level in the mix", ""),
    ("mixer.noise", "noise level", ""),
    ("mm.{adsr1,adsr2,lfo1,lfo2}_{vco1p,vco1a,vco2p,vco2a,noisea}",
     "modulation-matrix amount: envelope or LFO → oscillator pitch (p) or amplitude (a), "
     "or noise amplitude", ""),
    ("vco{1,2}.tuning", "oscillator tuning", "st"),
    ("vco{1,2}.mod_depth", "oscillator pitch-modulation depth", "st"),
    ("vco{1,2}.initial_phase", "oscillator start phase", "rad"),
    ("vco2.shape", "oscillator 2 shape: 0 square, 1 sawtooth", ""),
]
_TS_KEYBOARD = (10, 11)        # keyboard.midi_f0, keyboard.duration: from MIDI


def _ts_index(name: str, names: list[str]) -> int:
    i = names.index(name)
    return i if i < _TS_KEYBOARD[0] else i + 2       # 76-vector -> 78-tensor


def _ts_value(x: float, lo: float, hi: float, curve: float, sym: bool) -> float:
    """torchsynth_differentiable._from_0to1 for one float."""
    if not sym:
        return lo + (hi - lo) * (x ** (1.0 / curve) if curve != 1.0 else x)
    d = 2.0 * x - 1.0
    if curve != 1.0 and d != 0.0:
        d = math.copysign(abs(d) ** (1.0 / curve), d)
    return lo + (hi - lo) / 2.0 * (d + 1.0)


def _power(curve: float, sym: bool) -> str:
    """TorchSynth curve c: value = lo + (hi - lo) p^(1/c); symmetric ranges
    apply the power to |2p - 1| and keep its sign."""
    e = round(1.0 / curve)
    if not math.isclose(e, 1.0 / curve):
        raise ValueError(f"unexpected TorchSynth curve {curve}")
    if sym:
        return f"symmetric power, |2p − 1|{_sup(str(e))}" if e != 1 else "linear"
    return "linear" if e == 1 else f"power, p{_sup(str(e))}"


def _torchsynth() -> list[Row]:
    from synths.torchsynth_synth import _PARAM_NAMES as names
    from torchsynth_differentiable import PARAM_RANGES
    rows = []
    for pattern, function, unit in _TS_GROUPS:
        specs = {PARAM_RANGES[_ts_index(n, names)] for n in expand(pattern)}
        if len(specs) != 1:
            raise ValueError(f"TorchSynth group {pattern} mixes ranges: {specs}")
        lo, hi, curve, sym = specs.pop()
        u = _u(unit)
        if unit == "rad" and math.isclose(hi, math.pi):
            rng, anc = "−π to π rad", "0 rad"
        else:
            rng = f"±{num(hi)}{u}" if lo == -hi else f"{num(lo)} to {num(hi)}{u}" if lo < 0 \
                else f"{num(lo)}–{num(hi)}{u}"
            v = _ts_value(0.5, lo, hi, curve, sym)
            anc = ("≈ 10⁻¹²" if 0 < v < 1e-9 else num(v, 3)) + u
        rows.append(Row(pattern, function, rng, _power(curve, sym), anc))
    return rows


# ── FluidSynth (CCs from render(); generators derived from _GEN_MAP) ──────────

_FS_CC = ("cc.{modulation,breath,expression,balance,pan,brightness,resonance,attack_time,"
          "release_time,vib_rate,vib_depth,vib_delay,portamento,reverb,chorus,tremolo,phaser,detune}")
# (pattern, function, native unit of _GEN_MAP, display unit, scale to display unit)
_FS_GEN_GROUPS = [
    ("gen.{vol_attack,vol_decay,vol_release,mod_attack,mod_decay,mod_release}",
     "volume- and modulation-envelope attack, decay and release time", "timecents", "timecents", 1),
    ("gen.{vol_hold,mod_hold,mod_lfo_dly,vib_lfo_dly}", "envelope hold and LFO delay time",
     "timecents", "timecents", 1),
    ("gen.vol_sustain", "volume-envelope sustain (attenuation)", "cB", "dB", 0.1),
    ("gen.mod_sustain", "modulation-envelope sustain", "0.1 %", "%", 0.1),
    ("gen.attenuation", "initial attenuation", "cB", "dB", 0.1),
    ("gen.filter_fc", "low-pass filter cutoff", "cents", "cents", 1),
    ("gen.filter_q", "low-pass filter Q", "cB", "dB", 0.1),
    ("gen.{mod_env_flt,mod_lfo_flt}", "modulation envelope or modulation LFO → cutoff",
     "cents", "cents", 1),
    ("gen.{mod_lfo_freq,vib_lfo_freq}", "modulation and vibrato LFO rate", "cents", "cents", 1),
    ("gen.{mod_lfo_pit,vib_lfo_pit,mod_env_pit}", "modulation LFO, vibrato LFO or modulation "
     "envelope → pitch", "cents", "cents", 1),
    ("gen.coarse_tune", "coarse tuning", "st", "st", 1),
    ("gen.fine_tune", "fine tuning", "cents", "cents", 1),
    ("gen.scale_tuning", "scale tuning (pitch step per key)", "cents", "cents per key", 1),
    ("gen.mod_lfo_vol", "modulation LFO → volume", "cB", "dB", 0.1),
    ("gen.{reverb_send,chorus_send}", "reverb and chorus send", "0.1 %", "%", 0.1),
    ("gen.sample_start", "sample start offset", "samples", "samples", 1),
]


def _fluidsynth() -> list[Row]:
    from synths.fluidsynth_synth import _PARAM_NAMES as names, _GEN_MAP
    rows = [
        Row("note.velocity", "MIDI note velocity", "0–127", "not varied", "64", PIN_NOTE),
        Row("note.pitch_bend", "pitch bend (14-bit wheel value, ±2 st sensitivity)", "±2 st",
            "linear, 16 384 steps", "0 st"),
        Row("cc.volume", "channel volume, MIDI controller 7", "0–127", "not varied", "64", PIN_NOTE),
        Row(_FS_CC, "MIDI controllers 1, 2, 11, 8, 10, 74, 71, 73, 72, 76, 77, 78, 5, 91, 93, 92, "
            "95, 94 (in this order)", "0–127", "128 steps (⌊127 p⌋)", "63"),
    ]
    for pattern, function, _native, unit, scale in _FS_GEN_GROUPS:
        spans = {_GEN_MAP[names.index(n)][2] - _GEN_MAP[names.index(n)][1] for n in expand(pattern)}
        if len(spans) != 1:
            raise ValueError(f"FluidSynth group {pattern} mixes spans: {spans}")
        span = spans.pop() * scale
        half = span / 2
        extra = ""
        if unit == "timecents":
            extra = f" (time ×/÷ {2 ** (half / 1200):.0f})"
        elif unit == "cents" and half >= 1200:
            extra = f" ({num(half / 1200, 3)} oct)"
        rows.append(Row(pattern, function, f"preset ± {num(half, 6)} {unit}{extra}",
                        f"offset (p − 0.5) × {num(span, 6)} {unit}", "preset value"))
    return rows


# ── FM and additive sources in the Pedalboard frame ──────────────────────────

def _pedalboard_shared() -> list[Row]:
    """The 28 controls shared with the Pedalboard patch (pedalboard_arch_synth._shared,
    the same formulas as pedalboard_synth.render)."""
    return [
        Row("amp.{attack,decay}", "amplifier attack and decay time", *lin(0, 2, "s", floor="1 ms")),
        Row("amp.sustain", "amplifier sustain level", *lin(0, 1)),
        Row("amp.release", "amplifier release time; it also shortens the note",
            *lin(0, 5, "s", floor="1 ms")),
        Row("amp.alpha", "amplifier attack curvature α (attack ramp to the power 1/α)", *lin(0.1, 6)),
        Row("lfo1.rate", "LFO 1 rate", *lin(0.1, 20, "Hz")),
        Row("lfo1.pitch_depth", "LFO 1 → pitch of the whole voice, peak to peak", *lin(0, 4, "st")),
        Row("lfo1.amp_depth", "LFO 1 → amplitude", *lin(0, 0.5)),
        Row("lfo1.wave", "LFO 1 waveform: sine, saw, square, triangle", "4 shapes",
            "4 steps (at 0.33, 0.66, 0.83)", "saw"),
        Row("lfo1.delay", "LFO 1 onset delay", *lin(0, 2, "s")),
        Row("rev.{room_size,damp,width}", "reverb room size, damping and width", *lin(0, 1)),
        Row("rev.wet", "reverb wet level (dry level 1 − wet)", *lin(0, 0.7)),
        Row("cho.rate", "chorus rate", *lin(0.1, 10, "Hz")),
        Row("cho.{depth,mix}", "chorus depth and wet/dry balance", *lin(0, 1)),
        Row("cho.centre_delay", "chorus centre delay", *lin(1, 30, "ms")),
        Row("del.time", "delay time", *lin(0.01, 1, "s")),
        Row("del.feedback", "delay feedback", *lin(0, 0.9)),
        Row("del.mix", "delay wet/dry balance", *lin(0, 1)),
        Row("del.filter_hz", "low-pass filter before the delay", *lin(100, 8000, "Hz")),
        Row("dist.drive_db", "distortion drive", *lin(0, 40, "dB")),
        Row("dist.tone", "low-pass filter after the distortion", *lin(500, 8000, "Hz")),
        Row("dist.mix", "distortion wet/dry balance", *lin(0, 1)),
        Row("master.volume", "master volume", *lin(0.1, 1)),
        Row("master.tune", "master tune", *lin(-12, 12, "st")),
        Row("master.phaser_mix", "phaser wet level (phaser off below 0.01)", *lin(0, 0.8)),
    ]


def _pedalboard_fm() -> list[Row]:
    return _pedalboard_shared() + [
        Row("fm.ratio", "modulator to carrier frequency ratio", *logmap(0.25, 16, "")),
        Row("fm.fine", "modulator detune", *lin(-50, 50, "cents")),
        Row("fm.index", "peak modulation index", *lin(0, 10)),
        Row("fm.env_attack", "index-envelope attack time", *lin(0, 0.5, "s", floor="1 ms")),
        Row("fm.{env_decay,env_release}", "index-envelope decay and release time",
            *lin(0, 2, "s", floor="1 ms")),
        Row("fm.env_sustain", "index-envelope sustain level", *lin(0, 1)),
        Row("fm.env_depth", "share of the index that follows the envelope", *lin(0, 1)),
    ]


def _pedalboard_add() -> list[Row]:
    return _pedalboard_shared() + [
        Row("add.partials", "number of harmonic partials", "1–32",
            "32 steps (1 + ⌊31.999 p⌋)", "16"),
        Row("add.tilt", "spectral tilt t: partial k has amplitude k to the power −t", *lin(0, 2)),
        Row("add.even", "level of the even partials", *lin(0, 1)),
        Row("add.inharm", "stretch B: partial k at k f₀ times the square root of (1 + B k²)", *lin(0, 0.001)),
        Row("add.decay", "decay time constant of the fundamental", *lin(0.1, 5, "s")),
        Row("add.decay_tilt", "decay tilt d: partial k decays with the fundamental's time constant divided by k to the power d", *lin(0, 2)),
        Row("add.detune", "detune d: odd partials lowered and even partials raised by d", *lin(0, 20, "cents")),
    ]


_BUILDERS = {"torchsynth": _torchsynth, "pyo": _pyo, "pedalboard": _pedalboard,
             "csound": _csound, "fluidsynth": _fluidsynth,
             "pedalboard_fm": _pedalboard_fm, "pedalboard_add": _pedalboard_add}


def rows(backend: str) -> list[Row]:
    """The table rows of one backend, in display order."""
    return _BUILDERS[backend]()


def spec(backend: str) -> dict[str, Row]:
    """Per-parameter lookup: identifier -> its row."""
    out = {}
    for r in rows(backend):
        for n in expand(r.ids):
            if n in out:
                raise ValueError(f"{backend}: {n} appears in two rows")
            out[n] = r
    return out


def wrapper_names(backend: str) -> list[str]:
    import importlib
    if backend in ("pedalboard_fm", "pedalboard_add"):
        a = importlib.import_module("synths.pedalboard_arch_synth")
        return a.SHARED_NAMES + (a.FM_NAMES if backend == "pedalboard_fm" else a.ADD_NAMES)
    mod = {"torchsynth": "torchsynth_synth", "pyo": "pyo_synth", "pedalboard": "pedalboard_synth",
           "csound": "csound_synth", "fluidsynth": "fluidsynth_synth"}[backend]
    return list(importlib.import_module(f"synths.{mod}")._PARAM_NAMES)


def check() -> list[str]:
    """Consistency checks; returns a list of problems (empty = all good)."""
    import conditioning as C
    problems = []
    for b in _BUILDERS:
        try:
            sp = spec(b)
        except ValueError as e:
            problems.append(str(e))
            continue
        names = wrapper_names(b)
        missing = sorted(set(names) - set(sp))
        extra = sorted(set(sp) - set(names))
        if missing:
            problems.append(f"{b}: no row for {missing}")
        if extra:
            problems.append(f"{b}: rows name unknown parameters {extra}")
        nc_rows = {n for n, r in sp.items() if r.note == NC_NOTE}
        if nc_rows != set(C.NOT_CONNECTED.get(b, frozenset())):
            problems.append(f"{b}: not-connected rows {sorted(nc_rows)} != conditioning.NOT_CONNECTED")
        pin_rows = {n for n, r in sp.items() if r.note == PIN_NOTE}
        pinned = {n for n in C.TRIGGER_PINNED if n in names}
        if pin_rows != pinned:
            problems.append(f"{b}: pinned rows {sorted(pin_rows)} != conditioning.TRIGGER_PINNED")
    return problems


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    bad = check()
    for b in _BUILDERS:
        rs = rows(b)
        print(f"{b}: {len(rs)} rows, {len(spec(b))} parameters")
    print("check:", "OK" if not bad else "\n  ".join(["FAILED"] + bad))
