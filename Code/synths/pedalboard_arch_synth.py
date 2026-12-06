# -*- coding: utf-8 -*-
"""
synths/pedalboard_arch_synth.py
-------------------------------
One framework, three synthesis architectures (the architecture comparison).

Two patches in the Pedalboard framework that replace ONLY the sound source of
the existing subtractive Pedalboard patch (synths/pedalboard_synth.py):

  PedalboardFMSynth        two-operator FM (phase modulation) voice, 36 params
  PedalboardAdditiveSynth  additive voice of up to 32 partials,     35 params

Everything after the source is the subtractive patch's own processing, with
the same 28 controls, identifiers and formulas (copied from
PedalboardSynth.render, helpers _lfo/_adsr imported from it):

  source -> amp ADSR (same note-length rule: min(1 s, 3 - release - 0.05)) x
  LFO-1 tremolo x master volume -> low-pass filter -> delay -> chorus ->
  reverb -> distortion (wet/dry, post-tone) -> phaser

The subtractive patch's oscillators, noise, mixer, modulation envelope, LFO 2
and ladder filter belong to its source block and have no counterpart here.
LFO 1 modulates the pitch of the whole voice (both FM operators, every
partial); in the subtractive patch it modulates oscillator 1. No random
numbers are used: renders are deterministic.

Shared parameters (28, identical to PedalboardSynth):
  amp.attack/decay (0-2 s), amp.sustain (0-1), amp.release (0-5 s),
  amp.alpha (0.1-6), lfo1.rate (0.1-20 Hz), lfo1.pitch_depth (0-4 st p-p),
  lfo1.amp_depth (0-0.5), lfo1.wave (sine/saw/square/triangle),
  lfo1.delay (0-2 s), rev.room_size/damp/width (0-1), rev.wet (0-0.7),
  cho.rate (0.1-10 Hz), cho.depth/mix (0-1), cho.centre_delay (1-30 ms),
  del.time (0.01-1 s), del.feedback (0-0.9), del.mix (0-1),
  del.filter_hz (100-8000 Hz), dist.drive_db (0-40 dB), dist.tone
  (500-8000 Hz), dist.mix (0-1), master.volume (0.1-1), master.tune (+-12 st),
  master.phaser_mix (0-0.8)

FM source (8):
  fm.ratio        modulator:carrier ratio 0.25-16, logarithmic (2 at 0.5)
  fm.fine         modulator detune +-50 cents (0 at 0.5)
  fm.index        peak modulation index 0-10
  fm.env_attack   index envelope attack 0-0.5 s
  fm.env_decay    index envelope decay 0-2 s
  fm.env_sustain  index envelope sustain 0-1
  fm.env_release  index envelope release 0-2 s
  fm.env_depth    share of the index that follows the envelope 0-1
  y = sin(phi_c + I(t) sin(phi_m)),  I(t) = index ((1 - depth) + depth env(t))

Additive source (7):
  add.partials    number of harmonics 1-32 (32 equal steps; 16 at 0.5)
  add.tilt        amplitude of partial k = k^-t, t 0-2
  add.even        level of the even partials 0-1
  add.inharm      stretch B 0-0.001: f_k = k f0 sqrt(1 + B k^2)
  add.decay       decay time constant of the fundamental 0.1-5 s
  add.decay_tilt  partial k decays with tau_k = decay / k^d, d 0-2
  add.detune      partial k detuned by (-1)^k d cents, d 0-20
  Partials at or above 0.45 x the sample rate are left out. The sum is
  divided by the sum of the partial amplitudes, so the number of partials and
  the tilt change the spectrum, not the peak level.

Both sources are scaled to a peak of 0.3, close to the subtractive patch's
raw mix at the anchor, so the distortion stage sees a similar level.
"""

from __future__ import annotations

import math

import numpy as np

from .base_synth import Synth
from .pedalboard_synth import _adsr, _lfo

SHARED_NAMES = [
    "amp.attack", "amp.decay", "amp.sustain", "amp.release", "amp.alpha",
    "lfo1.rate", "lfo1.pitch_depth", "lfo1.amp_depth", "lfo1.wave", "lfo1.delay",
    "rev.room_size", "rev.wet", "rev.damp", "rev.width",
    "cho.rate", "cho.depth", "cho.mix", "cho.centre_delay",
    "del.time", "del.feedback", "del.mix", "del.filter_hz",
    "dist.drive_db", "dist.tone", "dist.mix",
    "master.volume", "master.tune", "master.phaser_mix",
]
FM_NAMES = ["fm.ratio", "fm.fine", "fm.index", "fm.env_attack", "fm.env_decay",
            "fm.env_sustain", "fm.env_release", "fm.env_depth"]
ADD_NAMES = ["add.partials", "add.tilt", "add.even", "add.inharm", "add.decay",
             "add.decay_tilt", "add.detune"]
assert len(SHARED_NAMES) == 28

SOURCE_PEAK = 0.3
MAX_PARTIALS = 32


def _shared(p: np.ndarray) -> dict:
    """Decode the 28 shared controls (p = the first 28 entries); the formulas
    are those of PedalboardSynth.render for the same identifiers."""
    s = {}
    s["aa"] = max(float(p[0]) * 2.0, 0.001)
    s["ad"] = max(float(p[1]) * 2.0, 0.001)
    s["as"] = float(p[2])
    s["ar"] = max(float(p[3]) * 5.0, 0.001)
    s["alp"] = 0.1 + float(p[4]) * 5.9
    s["l1_rate"] = 0.1 + float(p[5]) * 19.9
    s["l1_pitch"] = float(p[6]) * 4.0
    s["l1_amp_d"] = float(p[7]) * 0.5
    s["l1_wave"] = float(p[8])
    s["l1_delay"] = float(p[9]) * 2.0
    s["rv_room"] = float(p[10])
    s["rv_wet"] = float(p[11]) * 0.7
    s["rv_damp"] = float(p[12])
    s["rv_width"] = float(p[13])
    s["ch_rate"] = 0.1 + float(p[14]) * 9.9
    s["ch_depth"] = float(p[15])
    s["ch_mix"] = float(p[16])
    s["ch_cen"] = 1.0 + float(p[17]) * 29.0
    s["dl_time"] = 0.01 + float(p[18]) * 0.99
    s["dl_fb"] = float(p[19]) * 0.9
    s["dl_mix"] = float(p[20])
    s["dl_flt"] = 100.0 + float(p[21]) * 7900.0
    s["di_db"] = float(p[22]) * 40.0
    s["di_tone"] = 500.0 + float(p[23]) * 7500.0
    s["di_mix"] = float(p[24])
    s["mv"] = 0.1 + float(p[25]) * 0.9
    s["mt"] = (float(p[26]) - 0.5) * 24.0
    s["ph_mix"] = float(p[27]) * 0.8
    return s


class _PedalboardArch(Synth):
    """Shared frame: decode the shared controls, build the time base, the
    pitch factor of LFO 1 and the note length, call the source, then apply
    the subtractive patch's amplifier and effects chain."""

    _SOURCE_NAMES: list[str] = []

    def __init__(self, midi_file: str, sample_rate: int = 44100,
                 duration_sec: float = 3.0) -> None:
        try:
            import pedalboard  # noqa: F401
        except ImportError as e:
            raise ImportError("pedalboard is required: pip install pedalboard") from e
        super().__init__(midi_file, sample_rate, duration_sec)

    @property
    def n_parameters(self) -> int:
        return len(self.parameter_names)

    @property
    def parameter_names(self) -> list[str]:
        return SHARED_NAMES + self._SOURCE_NAMES

    def _source(self, q: np.ndarray, t: np.ndarray, f0: float, pitch_factor: np.ndarray,
                note_dur: float) -> np.ndarray:
        raise NotImplementedError

    def render(self, parameters: np.ndarray) -> np.ndarray:
        self.validate_parameters(parameters)
        from pedalboard import Chorus, Delay, Distortion, LowpassFilter, Pedalboard, Phaser, Reverb

        p = parameters.astype(np.float64)
        s = _shared(p[:28])
        q = p[28:]
        sr, n = self.sample_rate, self.n_audio
        t = np.arange(n, dtype=np.float64) / sr

        f0 = 440.0 * 2.0 ** ((self.midi_note - 69 + s["mt"]) / 12.0)
        lfo1 = _lfo(t, s["l1_rate"], s["l1_wave"])
        lfo1_del = np.where(t < s["l1_delay"], 0.0, lfo1)
        pitch_factor = 2.0 ** (s["l1_pitch"] * lfo1_del / 24.0)
        note_dur = min(self.midi_duration, self.duration_sec - s["ar"] - 0.05)

        src = self._source(q, t, f0, pitch_factor, note_dur)

        amp_env = _adsr(n, sr, s["aa"], s["ad"], s["as"], s["ar"], note_dur, alpha=s["alp"])
        tremo = 1.0 + lfo1_del * s["l1_amp_d"]
        audio = (src * amp_env * tremo * s["mv"]).astype(np.float32)

        pb_audio = audio.reshape(1, -1)
        effects = Pedalboard([
            LowpassFilter(cutoff_frequency_hz=s["dl_flt"]),
            Delay(delay_seconds=s["dl_time"], feedback=s["dl_fb"], mix=s["dl_mix"]),
            Chorus(rate_hz=s["ch_rate"], depth=s["ch_depth"],
                   centre_delay_ms=s["ch_cen"], mix=s["ch_mix"]),
            Reverb(room_size=s["rv_room"], wet_level=s["rv_wet"],
                   dry_level=max(0.0, 1.0 - s["rv_wet"]),
                   damping=s["rv_damp"], width=s["rv_width"]),
        ])
        pb_audio = effects(pb_audio, sample_rate=sr)

        dist_board = Pedalboard([Distortion(drive_db=s["di_db"]),
                                 LowpassFilter(cutoff_frequency_hz=s["di_tone"])])
        dist_sig = dist_board(pb_audio.copy(), sample_rate=sr)
        pb_audio = pb_audio * (1.0 - s["di_mix"]) + dist_sig * s["di_mix"]

        if s["ph_mix"] > 0.01:
            pb_audio = Pedalboard([Phaser(mix=s["ph_mix"])])(pb_audio, sample_rate=sr)

        return pb_audio[0, :n].astype(np.float32)


def fm_decode(q: np.ndarray) -> dict:
    """FM source controls (q = the 8 entries after the shared block)."""
    return {
        "ratio": 0.25 * 64.0 ** float(q[0]),                 # 0.25-16, 2 at 0.5
        "fine_cents": (float(q[1]) - 0.5) * 100.0,           # +-50 cents
        "index": float(q[2]) * 10.0,                         # 0-10
        "ea": max(float(q[3]) * 0.5, 0.001),                 # 0-0.5 s
        "ed": max(float(q[4]) * 2.0, 0.001),                 # 0-2 s
        "es": float(q[5]),                                   # 0-1
        "er": max(float(q[6]) * 2.0, 0.001),                 # 0-2 s
        "depth": float(q[7]),                                # 0-1
    }


class PedalboardFMSynth(_PedalboardArch):
    """Two-operator FM voice with the Pedalboard patch's amplifier and effects."""

    _SOURCE_NAMES = FM_NAMES

    def _source(self, q, t, f0, pitch_factor, note_dur):
        d = fm_decode(q)
        sr, n = self.sample_rate, len(t)
        fc = f0 * pitch_factor
        fm = fc * d["ratio"] * 2.0 ** (d["fine_cents"] / 1200.0)
        phi_c = 2.0 * np.pi * np.cumsum(fc / sr)
        phi_m = 2.0 * np.pi * np.cumsum(fm / sr)
        env = _adsr(n, sr, d["ea"], d["ed"], d["es"], d["er"], note_dur).astype(np.float64)
        index = d["index"] * ((1.0 - d["depth"]) + d["depth"] * env)
        return SOURCE_PEAK * np.sin(phi_c + index * np.sin(phi_m))


def add_decode(q: np.ndarray) -> dict:
    """Additive source controls (q = the 7 entries after the shared block)."""
    return {
        "k_max": 1 + int(float(q[0]) * 31.999),              # 1-32, 16 at 0.5
        "tilt": float(q[1]) * 2.0,                           # 0-2
        "even": float(q[2]),                                 # 0-1
        "B": float(q[3]) * 0.001,                            # 0-0.001
        "decay": 0.1 + float(q[4]) * 4.9,                    # 0.1-5 s
        "decay_tilt": float(q[5]) * 2.0,                     # 0-2
        "detune_cents": float(q[6]) * 20.0,                  # 0-20 cents
    }


class PedalboardAdditiveSynth(_PedalboardArch):
    """Additive voice of up to 32 partials with the Pedalboard patch's
    amplifier and effects."""

    _SOURCE_NAMES = ADD_NAMES

    def _source(self, q, t, f0, pitch_factor, note_dur):
        d = add_decode(q)
        sr = self.sample_rate
        out = np.zeros_like(t)
        total = 0.0
        for k in range(1, d["k_max"] + 1):
            fk = k * f0 * math.sqrt(1.0 + d["B"] * k * k) \
                * 2.0 ** (((-1) ** k) * d["detune_cents"] / 1200.0)
            if fk >= 0.45 * sr:
                break
            ak = k ** (-d["tilt"]) * (d["even"] if k % 2 == 0 else 1.0)
            if ak == 0.0:
                continue
            tau = d["decay"] / k ** d["decay_tilt"]
            phi = 2.0 * np.pi * np.cumsum(fk * pitch_factor / sr)
            out += ak * np.exp(-t / tau) * np.sin(phi)
            total += ak
        if total == 0.0:
            return out
        return SOURCE_PEAK * out / total
