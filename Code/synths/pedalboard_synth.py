# -*- coding: utf-8 -*-
"""
synths/pedalboard_synth.py
---------------------------
Pedalboard child class — 55-parameter synthesizer.
Oscillators and envelopes are implemented in numpy; the effects chain
uses Spotify's Pedalboard library (Reverb, Chorus, Delay, LadderFilter,
Distortion).  No VST3 plugin required.

Parameter layout (all normalized [0, 1]):
  ── Oscillator 1 (5) ────────────────────────────────────────────────────────
  0  osc1.wave           0 = sine  →  1 = sawtooth
  1  osc1.amplitude      0 → 1
  2  osc1.detune_c       ±12 semitones (0=−12, 0.5=0, 1=+12)
  3  osc1.detune_f       ±1 semitone fine (0=−1, 0.5=0, 1=+1)
  4  osc1.octave         {−2,−1,0,+1,+2} octaves (quantised)
  ── Oscillator 2 (5) ────────────────────────────────────────────────────────
  5  osc2.wave           0 = sine  →  1 = sawtooth
  6  osc2.amplitude      0 → 1
  7  osc2.detune_c       ±12 semitones
  8  osc2.detune_f       ±1 semitone fine
  9  osc2.octave         {−2,−1,0,+1,+2} octaves (quantised)
  ── Oscillator Mix (3) ──────────────────────────────────────────────────────
 10  mix.osc1            0 → 1
 11  mix.osc2            0 → 1
 12  mix.noise           0 → 0.5
  ── Amplitude Envelope (5) ──────────────────────────────────────────────────
 13  amp.attack          0 → 2 s
 14  amp.decay           0 → 2 s
 15  amp.sustain         0 → 1
 16  amp.release         0 → 5 s
 17  amp.alpha           envelope curve  0.1 → 6.0 (gamma applied in numpy)
  ── Modulation Envelope (5) ─────────────────────────────────────────────────
 18  mod.attack          0 → 2 s
 19  mod.decay           0 → 2 s
 20  mod.sustain         0 → 1
 21  mod.release         0 → 5 s
 22  mod.depth           → filter cutoff depth  0 → 4000 Hz
  ── Filter — Pedalboard LadderFilter (6) ────────────────────────────────────
 23  flt.cutoff          log  200 Hz (0) → 8000 Hz (1)
 24  flt.resonance       0 → 0.9
 25  flt.mode            0 = LPF12 / 0.25 = LPF24 / 0.5 = HPF12 / 0.75 = HPF24 / 1 = BPF24
 26  flt.env_depth       mod env → cutoff  0 → 4000 Hz
 27  flt.lfo2_depth      LFO2 → cutoff    0 → 2000 Hz
 28  flt.key_follow      note pitch → cutoff offset  0 → 1
  ── LFO 1 — Pitch + Amplitude (5) ───────────────────────────────────────────
 29  lfo1.rate           0.1 Hz → 20 Hz
 30  lfo1.pitch_depth    0 → 4 semitones peak-to-peak
 31  lfo1.amp_depth      0 → 0.5 amplitude modulation
 32  lfo1.wave           0=sin / 0.33=tri / 0.66=saw / 1=sqr (numpy)
 33  lfo1.delay          onset delay  0 → 2 s
  ── LFO 2 — Filter (4) ──────────────────────────────────────────────────────
 34  lfo2.rate           0.1 Hz → 20 Hz
 35  lfo2.flt_depth      0 → 2000 Hz
 36  lfo2.wave           0=sin / 0.33=tri / 0.66=saw / 1=sqr
 37  lfo2.delay          onset delay  0 → 2 s
  ── Reverb — Pedalboard Reverb (4) ──────────────────────────────────────────
 38  rev.room_size       0 → 1
 39  rev.wet             0 → 0.7
 40  rev.damp            0 → 1
 41  rev.width           stereo width  0 → 1
  ── Chorus — Pedalboard Chorus (4) ──────────────────────────────────────────
 42  cho.rate            0.1 Hz → 10 Hz
 43  cho.depth           0 → 1
 44  cho.mix             0 → 1
 45  cho.centre_delay    1 ms → 30 ms
  ── Delay — Pedalboard Delay (4) ────────────────────────────────────────────
 46  del.time            0.01 s → 1 s
 47  del.feedback        0 → 0.9
 48  del.mix             0 → 1
 49  del.filter_hz       Pedalboard Delay has no per-feedback LP; maps to
                         a LowpassFilter inserted before Delay (100 → 8000 Hz)
  ── Distortion — Pedalboard Distortion (3) ───────────────────────────────────
 50  dist.drive_db       0 dB → 40 dB
 51  dist.tone           LP post-tone  0 = dark (500 Hz) → 1 = bright (8000 Hz)
 52  dist.mix            0 = clean  →  1 = full distortion
  ── Master (3) ───────────────────────────────────────────────────────────────
 53  master.volume       0.1 → 1.0
 54  master.tune         ±12 semitones (0=−12, 0.5=0, 1=+12)
 55  master.phaser_mix   Pedalboard Phaser wet level  0 → 0.8

Requirements:
    pip install pedalboard
"""

from __future__ import annotations

import math

import numpy as np

from .base_synth import Synth

_PARAM_NAMES = [
    # OSC1
    "osc1.wave",        "osc1.amplitude",   "osc1.detune_c",    "osc1.detune_f",    "osc1.octave",
    # OSC2
    "osc2.wave",        "osc2.amplitude",   "osc2.detune_c",    "osc2.detune_f",    "osc2.octave",
    # Mix
    "mix.osc1",         "mix.osc2",         "mix.noise",
    # Amp Env
    "amp.attack",       "amp.decay",        "amp.sustain",      "amp.release",      "amp.alpha",
    # Mod Env
    "mod.attack",       "mod.decay",        "mod.sustain",      "mod.release",      "mod.depth",
    # Filter
    "flt.cutoff",       "flt.resonance",    "flt.mode",         "flt.env_depth",    "flt.lfo2_depth",   "flt.key_follow",
    # LFO1
    "lfo1.rate",        "lfo1.pitch_depth", "lfo1.amp_depth",   "lfo1.wave",        "lfo1.delay",
    # LFO2
    "lfo2.rate",        "lfo2.flt_depth",   "lfo2.wave",        "lfo2.delay",
    # Reverb
    "rev.room_size",    "rev.wet",          "rev.damp",         "rev.width",
    # Chorus
    "cho.rate",         "cho.depth",        "cho.mix",          "cho.centre_delay",
    # Delay
    "del.time",         "del.feedback",     "del.mix",          "del.filter_hz",
    # Distortion
    "dist.drive_db",    "dist.tone",        "dist.mix",
    # Master
    "master.volume",    "master.tune",      "master.phaser_mix",
]
assert len(_PARAM_NAMES) == 56, len(_PARAM_NAMES)


class PedalboardSynth(Synth):
    """
    55-parameter synthesizer using numpy oscillators + Pedalboard FX chain.

    Args:
        midi_file:   Path to MIDI file.
        sample_rate: Sample rate in Hz (default 44100).
        duration_sec: Clip length in seconds (default 3.0).
    """

    def __init__(self, midi_file: str, sample_rate: int = 44100,
                 duration_sec: float = 3.0) -> None:
        try:
            import pedalboard  # noqa: F401
        except ImportError as e:
            raise ImportError("pedalboard is required: pip install pedalboard") from e
        super().__init__(midi_file, sample_rate, duration_sec)

    @property
    def n_parameters(self) -> int:
        return 56

    @property
    def parameter_names(self) -> list[str]:
        return _PARAM_NAMES

    def render(self, parameters: np.ndarray) -> np.ndarray:
        self.validate_parameters(parameters)
        from pedalboard import (Pedalboard, Reverb, Chorus, Delay, Distortion,
                                LadderFilter, LowpassFilter, Phaser)

        p = parameters.astype(np.float64)
        sr = self.sample_rate
        n  = self.n_audio

        # ── Denormalize ────────────────────────────────────────────────────
        o1_wave  = float(p[0])
        o1_amp   = float(p[1]) * 0.8
        o1_det_c = (float(p[2]) - 0.5) * 24.0
        o1_det_f = (float(p[3]) - 0.5) * 2.0
        o1_oct   = (round(float(p[4]) * 4) - 2) * 12

        o2_wave  = float(p[5])
        o2_amp   = float(p[6]) * 0.8
        o2_det_c = (float(p[7]) - 0.5) * 24.0
        o2_det_f = (float(p[8]) - 0.5) * 2.0
        o2_oct   = (round(float(p[9]) * 4) - 2) * 12

        m1 = float(p[10])
        m2 = float(p[11])
        mn = float(p[12]) * 0.5

        aa  = max(float(p[13]) * 2.0, 0.001)
        ad  = max(float(p[14]) * 2.0, 0.001)
        as_ = float(p[15])
        ar  = max(float(p[16]) * 5.0, 0.001)
        alp = 0.1 + float(p[17]) * 5.9

        ma  = max(float(p[18]) * 2.0, 0.001)
        md  = max(float(p[19]) * 2.0, 0.001)
        ms  = float(p[20])
        mr  = max(float(p[21]) * 5.0, 0.001)
        m_d = float(p[22]) * 4000.0

        fcut   = 200.0 * math.exp(math.log(40.0) * p[23])
        fres   = float(p[24]) * 0.9
        fmode  = float(p[25])
        f_env  = float(p[26]) * 4000.0
        f_lfo  = float(p[27]) * 2000.0
        f_key  = float(p[28])

        l1_rate  = 0.1 + float(p[29]) * 19.9
        l1_pitch = float(p[30]) * 4.0
        l1_amp_d = float(p[31]) * 0.5
        l1_wave  = float(p[32])
        l1_delay = float(p[33]) * 2.0

        l2_rate  = 0.1 + float(p[34]) * 19.9
        l2_flt   = float(p[35]) * 2000.0
        l2_wave  = float(p[36])
        l2_delay = float(p[37]) * 2.0

        rv_room  = float(p[38])
        rv_wet   = float(p[39]) * 0.7
        rv_damp  = float(p[40])
        rv_width = float(p[41])

        ch_rate  = 0.1 + float(p[42]) * 9.9
        ch_depth = float(p[43])
        ch_mix   = float(p[44])
        ch_cen   = 1.0 + float(p[45]) * 29.0

        dl_time  = 0.01 + float(p[46]) * 0.99
        dl_fb    = float(p[47]) * 0.9
        dl_mix   = float(p[48])
        dl_flt   = 100.0 + float(p[49]) * 7900.0

        di_db    = float(p[50]) * 40.0
        di_tone  = 500.0 + float(p[51]) * 7500.0
        di_mix   = float(p[52])

        mv       = 0.1 + float(p[53]) * 0.9
        mt       = (float(p[54]) - 0.5) * 24.0
        ph_mix   = float(p[55]) * 0.8

        # ── Frequencies ────────────────────────────────────────────────────
        base     = self.midi_note - 69 + mt
        freq1    = 440.0 * 2.0 ** ((base + o1_det_c + o1_oct) / 12.0 + o1_det_f / 12.0)
        freq2    = 440.0 * 2.0 ** ((base + o2_det_c + o2_oct) / 12.0 + o2_det_f / 12.0)
        pitch_hz = 440.0 * 2.0 ** (base / 12.0)
        fcut_kf  = fcut + f_key * (pitch_hz - 440.0)

        t = np.arange(n, dtype=np.float64) / sr

        # ── LFO 1 ──────────────────────────────────────────────────────────
        lfo1     = _lfo(t, l1_rate, l1_wave)
        lfo1_del = np.where(t < l1_delay, 0.0, lfo1)

        # ── LFO 2 ──────────────────────────────────────────────────────────
        lfo2     = _lfo(t, l2_rate, l2_wave)
        lfo2_del = np.where(t < l2_delay, 0.0, lfo2)

        # ── Oscillator 1 with pitch LFO ────────────────────────────────────
        pit_dev1 = freq1 * (2.0 ** (l1_pitch * lfo1_del / 24.0) - 1.0)
        phi1     = 2.0 * np.pi * np.cumsum((freq1 + pit_dev1) / sr)
        osc1_s   = np.sin(phi1)
        osc1_w   = 2.0 * (np.cumsum(np.ones(n) * freq1 / sr) % 1.0) - 1.0  # saw
        osc1     = ((1.0 - o1_wave) * osc1_s + o1_wave * osc1_w) * o1_amp

        # ── Oscillator 2 (no pitch LFO) ────────────────────────────────────
        phi2     = 2.0 * np.pi * np.cumsum(np.full(n, freq2 / sr))
        osc2_s   = np.sin(phi2)
        osc2_w   = 2.0 * (np.cumsum(np.ones(n) * freq2 / sr) % 1.0) - 1.0
        osc2     = ((1.0 - o2_wave) * osc2_s + o2_wave * osc2_w) * o2_amp

        # ── Noise ──────────────────────────────────────────────────────────
        rng  = np.random.default_rng(42)
        noise = rng.uniform(-1.0, 1.0, n) * mn

        raw = (osc1 * m1 + osc2 * m2 + noise) * 0.5

        # ── Mod envelope ───────────────────────────────────────────────────
        note_dur = min(self.midi_duration, self.duration_sec - ar - 0.05)
        mod_env  = _adsr(n, sr, ma, md, ms, mr, note_dur)

        # ── Amp envelope + LFO1 tremolo ────────────────────────────────────
        amp_env  = _adsr(n, sr, aa, ad, as_, ar, note_dur, alpha=alp)
        tremo    = 1.0 + lfo1_del * l1_amp_d
        audio    = (raw * amp_env * tremo * mv).astype(np.float32)

        # ── LadderFilter (Pedalboard) ─────────────────────────────────────
        # Determine mode from parameter
        modes = [LadderFilter.Mode.LPF12, LadderFilter.Mode.LPF24,
                 LadderFilter.Mode.HPF12, LadderFilter.Mode.HPF24,
                 LadderFilter.Mode.BPF24]
        mode_idx = min(int(fmode * len(modes)), len(modes) - 1)

        # Cutoff with LFO2 + mod env modulation (clamp to valid range)
        fc_mod = np.clip(
            fcut_kf + f_lfo * lfo2_del + f_env * mod_env + m_d * mod_env,
            20.0, 20000.0,
        )
        fc_mean = float(np.mean(fc_mod))  # pedalboard LadderFilter takes a scalar

        pb_audio = audio.reshape(1, -1)
        flt_board = Pedalboard([
            LadderFilter(mode=modes[mode_idx], cutoff_hz=fc_mean, resonance=fres,
                         drive=1.0 + fres * 2.0),
        ])
        pb_audio = flt_board(pb_audio, sample_rate=sr)

        # ── Effects chain ──────────────────────────────────────────────────
        effects = Pedalboard([
            LowpassFilter(cutoff_frequency_hz=dl_flt),
            Delay(delay_seconds=dl_time, feedback=dl_fb, mix=dl_mix),
            Chorus(rate_hz=ch_rate, depth=ch_depth,
                   centre_delay_ms=ch_cen, mix=ch_mix),
            Reverb(room_size=rv_room, wet_level=rv_wet,
                   dry_level=max(0.0, 1.0 - rv_wet),
                   damping=rv_damp, width=rv_width),
        ])
        pb_audio = effects(pb_audio, sample_rate=sr)

        # ── Distortion (wet/dry mix) ────────────────────────────────────────
        dist_board = Pedalboard([Distortion(drive_db=di_db),
                                  LowpassFilter(cutoff_frequency_hz=di_tone)])
        dist_sig = dist_board(pb_audio.copy(), sample_rate=sr)
        pb_audio = pb_audio * (1.0 - di_mix) + dist_sig * di_mix

        # ── Phaser ─────────────────────────────────────────────────────────
        if ph_mix > 0.01:
            pha_board = Pedalboard([Phaser(mix=ph_mix)])
            pb_audio  = pha_board(pb_audio, sample_rate=sr)

        return pb_audio[0, :n].astype(np.float32)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _lfo(t: np.ndarray, rate: float, wave: float) -> np.ndarray:
    """Generate a normalized LFO signal (−1 to 1) for time vector t."""
    phi = 2.0 * np.pi * rate * t
    if wave < 0.33:
        return np.sin(phi)
    elif wave < 0.66:
        return 2.0 * (t * rate % 1.0) - 1.0       # sawtooth
    elif wave < 0.83:
        return np.sign(np.sin(phi))                 # square
    else:
        # triangle
        saw = 2.0 * (t * rate % 1.0) - 1.0
        return 2.0 * np.abs(saw) - 1.0


def _adsr(n: int, sr: int, attack: float, decay: float, sustain: float,
          release: float, note_dur: float, alpha: float = 1.0) -> np.ndarray:
    """Float32 ADSR envelope with optional power-curve shaping."""
    env      = np.zeros(n, dtype=np.float64)
    note_end = max(0, min(int(note_dur * sr), n))
    att_end  = min(int(attack * sr), note_end)
    dec_end  = min(att_end + int(decay * sr), note_end)

    if att_end > 0:
        env[:att_end] = np.linspace(0.0, 1.0, att_end) ** (1.0 / max(alpha, 0.1))
    if dec_end > att_end:
        env[att_end:dec_end] = np.linspace(1.0, sustain, dec_end - att_end)
    if note_end > dec_end:
        env[dec_end:note_end] = sustain
    rel_end   = min(note_end + int(release * sr), n)
    rel_len   = rel_end - note_end          # actual number of samples available
    if rel_len > 0:
        env[note_end:rel_end] = np.linspace(sustain, 0.0, rel_len)

    return env.astype(np.float32)
