# -*- coding: utf-8 -*-
"""
synths/pyo_synth.py
--------------------
Pyo child class — 55-parameter subtractive synthesizer.

Parameter layout (all normalized [0, 1]):
  ── Oscillator 1 (5) ───────────────────────────────────────────────────────
  0  osc1.wave           0 = sine  →  1 = sawtooth
  1  osc1.amplitude      0 → 1
  2  osc1.detune_c       ±12 semitones (0=−12, 0.5=0, 1=+12)
  3  osc1.detune_f       ±1 semitone fine (0=−1, 0.5=0, 1=+1)
  4  osc1.octave         {−2,−1,0,+1,+2} octaves (0→1 quantised)
  ── Oscillator 2 (5) ───────────────────────────────────────────────────────
  5  osc2.wave           0 = sine  →  1 = sawtooth
  6  osc2.amplitude      0 → 1
  7  osc2.detune_c       ±12 semitones
  8  osc2.detune_f       ±1 semitone fine
  9  osc2.octave         {−2,−1,0,+1,+2} octaves
  ── Oscillator Mix (3) ─────────────────────────────────────────────────────
 10  mix.osc1            OSC1 level  0 → 1
 11  mix.osc2            OSC2 level  0 → 1
 12  mix.noise           Noise level 0 → 0.5
  ── Amplitude Envelope (5) ─────────────────────────────────────────────────
 13  amp.attack          0 → 2 s
 14  amp.decay           0 → 2 s
 15  amp.sustain         0 → 1
 16  amp.release         0 → 5 s
 17  amp.alpha           envelope curve  0.1 → 6.0
  ── Modulation Envelope (5) ────────────────────────────────────────────────
 18  mod.attack          0 → 2 s
 19  mod.decay           0 → 2 s
 20  mod.sustain         0 → 1
 21  mod.release         0 → 5 s
 22  mod.depth           mod env → filter cutoff depth  0 → 4000 Hz
  ── Filter (6) ─────────────────────────────────────────────────────────────
 23  flt.cutoff          log  200 Hz (0) → 8000 Hz (1)
 24  flt.resonance       0 → 0.9
 25  flt.type            0 = LP  /  1 = HP (threshold 0.5)
 26  flt.env_depth       mod env → cutoff  0 → 4000 Hz
 27  flt.lfo2_depth      LFO2 → cutoff     0 → 2000 Hz
 28  flt.key_follow      note → cutoff offset  0 = none  →  1 = full
  ── LFO 1 — Pitch + Amplitude (5) ──────────────────────────────────────────
 29  lfo1.rate           0.1 Hz → 20 Hz
 30  lfo1.pitch_depth    0 → 4 semitones peak-to-peak
 31  lfo1.amp_depth      0 → 0.5 amplitude modulation depth
 32  lfo1.wave           0=saw / 0.33=saw_dn / 0.66=sqr / 1=tri
 33  lfo1.delay          onset delay  0 → 2 s
  ── LFO 2 — Filter (4) ─────────────────────────────────────────────────────
 34  lfo2.rate           0.1 Hz → 20 Hz
 35  lfo2.flt_depth      0 → 2000 Hz cutoff modulation
 36  lfo2.wave           0=saw / 0.33=saw_dn / 0.66=sqr / 1=tri
 37  lfo2.delay          onset delay  0 → 2 s
  ── Reverb (4) ─────────────────────────────────────────────────────────────
 38  rev.size            room size  0 → 1
 39  rev.level           wet level  0 → 0.7
 40  rev.damp            damping    0 → 1
 41  rev.pre_delay       pre-delay  0 → 0.2 s
  ── Chorus (4) ─────────────────────────────────────────────────────────────
 42  cho.rate            0.1 Hz → 10 Hz
 43  cho.depth           0 → 0.5
 44  cho.mix             wet/dry  0 → 1
 45  cho.feedback        0 → 0.8
  ── Delay (4) ──────────────────────────────────────────────────────────────
 46  del.time            0.01 s → 1 s
 47  del.feedback        0 → 0.9
 48  del.mix             wet/dry  0 → 1
 49  del.filter          feedback LP cutoff  200 → 8000 Hz
  ── Distortion (4) ─────────────────────────────────────────────────────────
 50  dist.drive          0 → 0.95
 51  dist.slope          tone  0 → 1
 52  dist.mix            wet/dry  0 → 1
 53  dist.input_gain     pre-distortion gain  0.1 → 4×
  ── Master (2) ─────────────────────────────────────────────────────────────
 54  master.volume       0.1 → 1.0
 55  master.tune         ±12 semitones (0=−12, 0.5=0, 1=+12)

Requirements:
    pip install pyo
"""

from __future__ import annotations

import math
import os
import tempfile
import wave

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
    "flt.cutoff",       "flt.resonance",    "flt.type",         "flt.env_depth",    "flt.lfo2_depth",   "flt.key_follow",
    # LFO1
    "lfo1.rate",        "lfo1.pitch_depth", "lfo1.amp_depth",   "lfo1.wave",        "lfo1.delay",
    # LFO2
    "lfo2.rate",        "lfo2.flt_depth",   "lfo2.wave",        "lfo2.delay",
    # Reverb
    "rev.size",         "rev.level",        "rev.damp",         "rev.pre_delay",
    # Chorus
    "cho.rate",         "cho.depth",        "cho.mix",          "cho.feedback",
    # Delay
    "del.time",         "del.feedback",     "del.mix",          "del.filter",
    # Distortion
    "dist.drive",       "dist.slope",       "dist.mix",         "dist.input_gain",
    # Master
    "master.volume",    "master.tune",
]
assert len(_PARAM_NAMES) == 56, len(_PARAM_NAMES)  # 5+5+3+5+5+6+5+4+4+4+4+4+2


class PyoSynth(Synth):
    """
    55-parameter subtractive synthesizer using the pyo DSP library.

    Signal chain:
        OSC1 (sine↔saw) + OSC2 (sine↔saw) + Noise →
        LFO1 pitch mod → Moog LP / HP filter ← mod env + LFO2 →
        Amp ADSR ← LFO1 amplitude mod →
        Distortion → Delay → Chorus → Reverb

    Args:
        midi_file:   Path to MIDI file.
        sample_rate: Sample rate in Hz (default 44100; pyo default).
        duration_sec: Clip length in seconds (default 3.0).
    """

    def __init__(self, midi_file: str, sample_rate: int = 44100,
                 duration_sec: float = 3.0) -> None:
        try:
            import pyo  # noqa: F401
        except ImportError as e:
            raise ImportError("pyo is required: pip install pyo") from e
        super().__init__(midi_file, sample_rate, duration_sec)

    @property
    def n_parameters(self) -> int:
        return 56

    @property
    def parameter_names(self) -> list[str]:
        return _PARAM_NAMES

    def render(self, parameters: np.ndarray) -> np.ndarray:
        self.validate_parameters(parameters)
        import pyo

        p = parameters.astype(np.float64)

        # ── OSC1 ───────────────────────────────────────────────────────────
        o1_wave   = float(p[0])
        o1_amp    = float(p[1]) * 0.8
        o1_det_c  = (float(p[2]) - 0.5) * 24.0
        o1_det_f  = (float(p[3]) - 0.5) * 2.0
        o1_oct    = (round(float(p[4]) * 4) - 2) * 12

        # ── OSC2 ───────────────────────────────────────────────────────────
        o2_wave   = float(p[5])
        o2_amp    = float(p[6]) * 0.8
        o2_det_c  = (float(p[7]) - 0.5) * 24.0
        o2_det_f  = (float(p[8]) - 0.5) * 2.0
        o2_oct    = (round(float(p[9]) * 4) - 2) * 12

        # ── Mix ────────────────────────────────────────────────────────────
        m1   = float(p[10])
        m2   = float(p[11])
        mn   = float(p[12]) * 0.5

        # ── Amp Env ────────────────────────────────────────────────────────
        aa   = max(float(p[13]) * 2.0,  0.002)
        ad   = max(float(p[14]) * 2.0,  0.002)
        as_  = float(p[15])
        ar   = max(float(p[16]) * 5.0,  0.002)

        # ── Mod Env ────────────────────────────────────────────────────────
        ma   = max(float(p[18]) * 2.0,  0.002)
        md   = max(float(p[19]) * 2.0,  0.002)
        ms   = float(p[20])
        mr   = max(float(p[21]) * 5.0,  0.002)
        m_dp = float(p[22]) * 4000.0

        # ── Filter ─────────────────────────────────────────────────────────
        fcut   = 200.0 * math.exp(math.log(40.0) * p[23])
        fres   = float(p[24]) * 0.9
        ftype  = 0 if float(p[25]) < 0.5 else 1
        f_env  = float(p[26]) * 4000.0
        f_lfo  = float(p[27]) * 2000.0
        f_key  = float(p[28])

        # ── LFO1 ───────────────────────────────────────────────────────────
        l1_rate  = 0.1 + float(p[29]) * 19.9
        l1_pitch = float(p[30]) * 4.0
        l1_amp   = float(p[31]) * 0.5
        l1_wave  = int(float(p[32]) * 3.99)
        l1_delay = float(p[33]) * 2.0

        # ── LFO2 ───────────────────────────────────────────────────────────
        l2_rate  = 0.1 + float(p[34]) * 19.9
        l2_flt   = float(p[35]) * 2000.0
        l2_wave  = int(float(p[36]) * 3.99)
        l2_delay = float(p[37]) * 2.0

        # ── Reverb ─────────────────────────────────────────────────────────
        rv_size  = float(p[38])
        rv_level = float(p[39]) * 0.7
        rv_damp  = float(p[40])
        rv_pre   = float(p[41]) * 0.2

        # ── Chorus ─────────────────────────────────────────────────────────
        ch_rate  = 0.1 + float(p[42]) * 9.9
        ch_depth = float(p[43]) * 0.5
        ch_mix   = float(p[44])
        ch_fb    = float(p[45]) * 0.8

        # ── Delay ──────────────────────────────────────────────────────────
        dl_time  = 0.01 + float(p[46]) * 0.99
        dl_fb    = float(p[47]) * 0.9
        dl_mix   = float(p[48])

        # ── Distortion ─────────────────────────────────────────────────────
        di_drv   = float(p[50]) * 0.95
        di_slp   = float(p[51])
        di_mix   = float(p[52])
        di_gain  = 0.1 + float(p[53]) * 3.9

        # ── Master ─────────────────────────────────────────────────────────
        mv       = 0.1 + float(p[54]) * 0.9
        mt       = (float(p[55]) - 0.5) * 24.0

        # ── Derived frequencies ────────────────────────────────────────────
        base = self.midi_note - 69 + mt
        freq1 = 440.0 * 2.0 ** ((base + o1_det_c + o1_oct) / 12.0 + o1_det_f / 12.0)
        freq2 = 440.0 * 2.0 ** ((base + o2_det_c + o2_oct) / 12.0 + o2_det_f / 12.0)
        pitch_hz = 440.0 * 2.0 ** (base / 12.0)
        fcut_kf  = fcut + f_key * (pitch_hz - 440.0)

        note_dur = min(self.midi_duration, self.duration_sec - ar - 0.05)
        note_dur = max(note_dur, 0.05)
        render_dur = note_dur + ar + rv_level * rv_size * 3 + 0.2

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()

        try:
            s = pyo.Server(sr=self.sample_rate, nchnls=1,
                           audio="offline", buffersize=512, duplex=0)
            s.verbosity = 0
            s.recordOptions(dur=render_dur, filename=tmp.name,
                            fileformat=0, sampletype=1)
            s.boot()

            # ── LFO 1 with delay envelope ──────────────────────────────────
            lfo1_raw = pyo.LFO(freq=l1_rate, type=l1_wave, mul=1.0)
            l1_del_e = pyo.Linseg([(0,0),(l1_delay,0),(l1_delay+0.005,1),(render_dur,1)])
            l1_del_e.play()
            lfo1     = pyo.Sig(lfo1_raw) * l1_del_e

            # ── LFO 2 with delay envelope ──────────────────────────────────
            lfo2_raw = pyo.LFO(freq=l2_rate, type=l2_wave, mul=1.0)
            l2_del_e = pyo.Linseg([(0,0),(l2_delay,0),(l2_delay+0.005,1),(render_dur,1)])
            l2_del_e.play()
            lfo2     = pyo.Sig(lfo2_raw) * l2_del_e

            # ── OSC1 pitch + frequency ─────────────────────────────────────
            l1_hz    = lfo1 * (freq1 * (2.0 ** (l1_pitch / 24.0) - 1.0))
            f1_sig   = pyo.Sig(freq1) + l1_hz

            o1_sin   = pyo.Sine(freq=f1_sig, mul=o1_amp)
            o1_saw   = pyo.Phasor(freq=f1_sig, mul=o1_amp * 2.0, add=-o1_amp)
            o1_out   = pyo.Interp(o1_sin, o1_saw, interp=o1_wave)

            # ── OSC2 ───────────────────────────────────────────────────────
            o2_sin   = pyo.Sine(freq=freq2, mul=o2_amp)
            o2_saw   = pyo.Phasor(freq=freq2, mul=o2_amp * 2.0, add=-o2_amp)
            o2_out   = pyo.Interp(o2_sin, o2_saw, interp=o2_wave)

            # ── Noise + raw mix ────────────────────────────────────────────
            noise    = pyo.Noise(mul=mn)
            raw      = (o1_out * m1 + o2_out * m2 + noise) * 0.5

            # ── Mod envelope ───────────────────────────────────────────────
            mod_env  = pyo.Adsr(attack=ma, decay=md, sustain=ms, release=mr,
                                dur=note_dur, mul=1.0)
            mod_env.play()

            # ── Filter + modulation ────────────────────────────────────────
            fcut_sig = pyo.Sig(fcut_kf) + lfo2 * l2_flt + mod_env * f_env + mod_env * m_dp
            fcut_cl  = pyo.Clip(fcut_sig, min=20.0, max=20000.0)

            flt = (pyo.MoogLP(raw, freq=fcut_cl, res=fres) if ftype == 0
                   else pyo.Biquadx(raw, freq=fcut_cl, q=max(fres*20, 0.5), type=1))

            # ── Amp envelope + LFO1 tremolo ────────────────────────────────
            amp_env  = pyo.Adsr(attack=aa, decay=ad, sustain=as_, release=ar,
                                dur=note_dur, mul=mv)
            amp_env.play()
            tremo    = pyo.Sig(1.0) + lfo1 * l1_amp
            vca      = flt * amp_env * tremo

            # ── Distortion ─────────────────────────────────────────────────
            pre      = pyo.Sig(vca, mul=di_gain)
            dist_s   = pyo.Disto(pre, drive=di_drv, slope=di_slp, mul=0.7)
            dist_out = pyo.Interp(vca, dist_s, interp=di_mix)

            # ── Delay ──────────────────────────────────────────────────────
            del_s    = pyo.Delay(dist_out, delay=dl_time, feedback=dl_fb, maxdelay=2.0)
            del_out  = pyo.Interp(dist_out, del_s, interp=dl_mix)

            # ── Chorus ─────────────────────────────────────────────────────
            cho_s    = pyo.Chorus(del_out, depth=ch_depth, feedback=ch_fb, bal=ch_mix)

            # ── Reverb ─────────────────────────────────────────────────────
            rev_s    = pyo.Freeverb(cho_s, size=rv_size, damp=rv_damp, bal=rv_level)

            rev_s.out()
            s.start()
            s.shutdown()

        except Exception as exc:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
            raise RuntimeError(f"Pyo rendering failed: {exc}") from exc

        audio = _read_wav_f32(tmp.name, self.n_audio)
        os.unlink(tmp.name)
        return audio


def _read_wav_f32(path: str, n_audio: int) -> np.ndarray:
    with wave.open(path, "r") as wf:
        raw = wf.readframes(wf.getnframes())
        sw  = wf.getsampwidth()
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    elif sw == 3:
        # 24-bit little-endian PCM (pyo recordOptions sampletype=1).
        # Decoding these bytes as 8-bit samples would produce 3x
        # time-stretched pseudo-noise (and constant -1.0 for silence) for
        # every pyo render, hence the explicit int24 assembly below.
        b   = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        val = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        val = np.where(val & 0x800000, val - 0x1000000, val)   # sign extension
        pcm = val.astype(np.float32) / 8388607.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483647.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    return pcm[:n_audio] if len(pcm) >= n_audio else np.pad(pcm, (0, n_audio - len(pcm)))
