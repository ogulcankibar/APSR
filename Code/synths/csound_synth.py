# -*- coding: utf-8 -*-
"""
synths/csound_synth.py
-----------------------
Csound child class — 52-parameter subtractive synthesizer via CSD template.

Parameter layout (all normalized [0, 1]):
  p4–p8   OSC1: wave_blend(sine↔saw), amplitude, detune_c(±12st), detune_f(±1st), octave
  p9–p13  OSC2: wave_blend, amplitude, detune_c, detune_f, octave
  p14–p16 Mix: osc1_level, osc2_level, noise_level
  p17–p21 Amp Env: attack, decay, sustain, release, alpha
  p22–p26 Mod Env: attack, decay, sustain, release, depth→filter(0–4000Hz)
  p27–p32 Filter: cutoff(200–8kHz log), resonance, type(LP/HP), env_depth, lfo2_depth, key_follow
  p33–p36 LFO1 (pitch+amp): rate, pitch_depth(0–4st), amp_depth, wave(0=sin..1=tri)
  p37–p40 LFO2 (filter): rate, flt_depth(0–2kHz), wave, delay
  p41–p43 Reverb: time(0.1–10s), level(0–0.7), damp
  p44–p46 Chorus: rate, depth, mix
  p47–p49 Delay: time(0.01–1s), feedback, mix
  p50–p52 Distortion: drive, tone, mix
  p53–p55 Master: volume, tune(±12st), lfo3_amp_rate

Requirements:
    pip install ctcsound
    Csound must be installed: https://csound.com/download.html
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np

from .base_synth import Synth


def _patch_csound_path() -> None:
    """Prepend common Windows Csound bin directories to PATH before ctcsound import."""
    candidates = [
        r"C:\Program Files\Csound6_x64\bin",
        r"C:\Program Files\Csound6\bin",
        r"C:\Program Files (x86)\Csound6\bin",
        r"C:\Csound6_x64\bin",
        r"C:\Csound\bin",
    ]
    current = os.environ.get("PATH", "")
    additions = [c for c in candidates if Path(c).is_dir() and c not in current]
    if additions:
        os.environ["PATH"] = ";".join(additions) + ";" + current

_PARAM_NAMES = [
    # OSC1 (5)
    "osc1.wave",        "osc1.amplitude",   "osc1.detune_c",    "osc1.detune_f",    "osc1.octave",
    # OSC2 (5)
    "osc2.wave",        "osc2.amplitude",   "osc2.detune_c",    "osc2.detune_f",    "osc2.octave",
    # Mix (3)
    "mix.osc1",         "mix.osc2",         "mix.noise",
    # Amp Env (5)
    "amp.attack",       "amp.decay",        "amp.sustain",      "amp.release",      "amp.alpha",
    # Mod Env (5)
    "mod.attack",       "mod.decay",        "mod.sustain",      "mod.release",      "mod.depth",
    # Filter (6)
    "flt.cutoff",       "flt.resonance",    "flt.type",         "flt.env_depth",    "flt.lfo2_depth",   "flt.key_follow",
    # LFO1 (4)
    "lfo1.rate",        "lfo1.pitch_depth", "lfo1.amp_depth",   "lfo1.wave",
    # LFO2 (4)
    "lfo2.rate",        "lfo2.flt_depth",   "lfo2.wave",        "lfo2.delay",
    # Reverb (3)
    "rev.time",         "rev.level",        "rev.damp",
    # Chorus (3)
    "cho.rate",         "cho.depth",        "cho.mix",
    # Delay (3)
    "del.time",         "del.feedback",     "del.mix",
    # Distortion (3)
    "dist.drive",       "dist.tone",        "dist.mix",
    # Master (3)
    "master.volume",    "master.tune",      "master.lfo3_rate",
]
assert len(_PARAM_NAMES) == 52, len(_PARAM_NAMES)

# ── CSD template ──────────────────────────────────────────────────────────────
# Parameters arrive as pfields p4..p55  (52 synthesis params)
_CSD = """\
<CsoundSynthesizer>
<CsOptions>
-o "{out}" -W -f -d --nodisplays -m 0
</CsOptions>
<CsInstruments>
sr       = {sr}
ksmps    = 64
nchnls   = 1
0dbfs    = 1

instr 1
  ; ── Pfields ─────────────────────────────────────────────────────────────
  ; OSC1
  io1blend  = p4    ; 0=sine 1=saw
  io1amp    = p5    ; 0..1
  io1detc   = p6    ; ±12 st
  io1detf   = p7    ; ±1 st fine
  io1oct    = p8    ; octave offset  {{-24,-12,0,12,24}} semitones

  ; OSC2
  io2blend  = p9
  io2amp    = p10
  io2detc   = p11
  io2detf   = p12
  io2oct    = p13

  ; Mix
  imx1      = p14   ; osc1 level
  imx2      = p15   ; osc2 level
  imxn      = p16   ; noise level

  ; Amp Envelope
  iaatt     = p17
  iadec     = p18
  iasus     = p19
  iarel     = p20
  iaalp     = p21   ; curve (0.1..6)

  ; Mod Envelope
  imatt     = p22
  imdec     = p23
  imsus     = p24
  imrel     = p25
  imdepth   = p26   ; 0..4000 Hz

  ; Filter
  icut      = p27   ; normalised → 200..8000 Hz
  ires      = p28   ; 0..0.9
  iftype    = p29   ; 0=LP, 1=HP
  ifenvd    = p30   ; mod env depth 0..4000 Hz
  iflfo2d   = p31   ; lfo2 depth 0..2000 Hz
  ifkey     = p32   ; key follow 0..1

  ; LFO1
  il1rate   = p33
  il1pitch  = p34   ; 0..4 semitones
  il1amp    = p35   ; 0..0.5
  il1wave   = p36   ; 0=sin 1=tri

  ; LFO2
  il2rate   = p37
  il2flt    = p38   ; 0..2000 Hz
  il2wave   = p39
  il2delay  = p40

  ; Reverb
  irvtime   = p41
  irvlevel  = p42
  irvdamp   = p43

  ; Chorus
  ichrate   = p44
  ichdepth  = p45
  ichmix    = p46

  ; Delay
  idltime   = p47
  idlfb     = p48
  idlmix    = p49

  ; Distortion
  ididrive  = p50
  iditone   = p51
  idimix    = p52

  ; Master
  imvol     = p53
  imtune    = p54   ; ±12 st
  il3rate   = p55   ; lfo3 rate (amp tremolo #2)

  ; ── Derived values ───────────────────────────────────────────────────────
  ifreqbase = {freq}
  ifreq1    = ifreqbase * semitone(imtune + io1detc + io1oct) * cent(io1detf * 100)
  ifreq2    = ifreqbase * semitone(imtune + io2detc + io2oct) * cent(io2detf * 100)
  icfhz     = 200 * exp(log(40) * icut) + ifkey * (ifreqbase - 440)

  idur      = p3
  inote_dur = {note_dur}

  ; ── Amp envelope (linsegr = auto-release on note-off) ────────────────────
  kamp_env linsegr 0, iaatt, 1, iadec, iasus, iarel, 0

  ; ── Mod envelope ─────────────────────────────────────────────────────────
  kmod_env linsegr 0, imatt, 1, imdec, imsus, imrel, 0

  ; ── LFO 1 (pitch + amplitude) ────────────────────────────────────────────
  klfo1 lfo 1, il1rate, round(il1wave)
  ; LFO1 → pitch vibrato
  kpdev1 = klfo1 * il1pitch * 100   ; in cents
  ; LFO1 → amplitude tremolo
  ktrem1 = 1 + klfo1 * il1amp

  ; ── LFO 2 (filter) with onset delay ─────────────────────────────────────
  klfo2 lfo 1, il2rate, round(il2wave)
  ; apply delay via envelope gate
  kl2gate linseg 0, il2delay, 0, 0.005, 1, idur-il2delay-0.005, 1
  klfo2   = klfo2 * kl2gate

  ; ── Oscillators ──────────────────────────────────────────────────────────
  ; OSC1: sine↔saw blend with pitch LFO
  asin1  poscil io1amp, ifreq1 * cent(kpdev1)
  asaw1  vco2   io1amp, ifreq1 * cent(kpdev1), 0
  aosc1  = asin1 * (1-io1blend) + asaw1 * io1blend

  ; OSC2: sine↔saw blend
  asin2  poscil io2amp, ifreq2
  asaw2  vco2   io2amp, ifreq2, 0
  aosc2  = asin2 * (1-io2blend) + asaw2 * io2blend

  ; Noise
  anoise rand imxn

  ; Raw mix
  araw   = (aosc1 * imx1 + aosc2 * imx2 + anoise) * 0.5

  ; ── Filter ───────────────────────────────────────────────────────────────
  kfcmod = kmod_env * ifenvd + klfo2 * iflfo2d
  kfc    = limit(icfhz + kfcmod, 20, 20000)

  if iftype < 0.5 then
    aflt moogvcf2 araw, kfc, ires
  else
    aflt buthp araw, kfc
  endif

  ; ── Amplitude VCA ─────────────────────────────────────────────────────────
  aamp   = aflt * kamp_env * ktrem1 * imvol * 0.8

  ; ── LFO 3 (additional tremolo) ───────────────────────────────────────────
  klfo3  lfo 1, il3rate, 0
  aamp   = aamp * (1 + klfo3 * 0.1)

  ; ── Distortion ───────────────────────────────────────────────────────────
  idrivescl = ididrive * 20 + 1
  idistfc   = 500 + iditone * 7500
  adist      distort1 aamp * idrivescl, ididrive, 0.5, 0, 0
  adist      tone adist, idistfc
  amix1     = aamp * (1-idimix) + adist * idimix * 0.5

  ; ── Delay (delayr must precede delayw in Csound) ─────────────────────────
  adel   delayr idltime
         delayw amix1 + adel * idlfb
  amix2  = amix1 * (1-idlmix) + adel * idlmix

  ; ── Chorus (vdelay-based) ─────────────────────────────────────────────────
  kchmod    lfo ichdepth * 4, ichrate, 0    ; ±4 ms LFO
  ach1      vdelay amix2, 20 + interp(kchmod), 50
  achout    = amix2 * (1-ichmix) + ach1 * ichmix

  ; ── Reverb ───────────────────────────────────────────────────────────────
  arev   reverb achout, irvtime
  afinal = achout * (1-irvlevel) + arev * irvlevel

  out afinal
endin
</CsInstruments>
<CsScore>
i1 0 {dur} {pfields}
</CsScore>
</CsoundSynthesizer>
"""


class CsoundSynth(Synth):
    """
    52-parameter subtractive synthesizer rendered via the Csound audio engine.

    Args:
        midi_file:   Path to MIDI file.
        sample_rate: Sample rate in Hz (default 48000).
        duration_sec: Clip length in seconds (default 3.0).
    """

    def __init__(self, midi_file: str, sample_rate: int = 48000,
                 duration_sec: float = 3.0) -> None:
        _patch_csound_path()
        try:
            import ctcsound  # noqa: F401
        except (ImportError, TypeError, OSError) as e:
            raise RuntimeError(
                "Csound system library not found.\n"
                "Install Csound from https://csound.com/download.html\n"
                "then restart your terminal so the DLL is on PATH.\n"
                f"(original error: {e})"
            ) from e
        super().__init__(midi_file, sample_rate, duration_sec)

    @property
    def n_parameters(self) -> int:
        return 52

    @property
    def parameter_names(self) -> list[str]:
        return _PARAM_NAMES

    def render(self, parameters: np.ndarray) -> np.ndarray:
        self.validate_parameters(parameters)
        import ctcsound

        p = parameters.astype(np.float64)

        # ── Denormalize ────────────────────────────────────────────────────
        # OSC1
        o1_blend = float(p[0])
        o1_amp   = float(p[1])
        o1_detc  = (float(p[2]) - 0.5) * 24.0
        o1_detf  = (float(p[3]) - 0.5) * 2.0
        o1_oct   = float((round(float(p[4]) * 4) - 2) * 12)
        # OSC2
        o2_blend = float(p[5])
        o2_amp   = float(p[6])
        o2_detc  = (float(p[7]) - 0.5) * 24.0
        o2_detf  = (float(p[8]) - 0.5) * 2.0
        o2_oct   = float((round(float(p[9]) * 4) - 2) * 12)
        # Mix
        m1, m2, mn = float(p[10]), float(p[11]), float(p[12]) * 0.5
        # Amp Env
        aa, ad, as_, ar = (max(float(p[i]) * 2.0, 0.001) for i in (13, 14, 16, 16))
        aa  = max(float(p[13]) * 2.0, 0.001)
        ad  = max(float(p[14]) * 2.0, 0.001)
        as_ = float(p[15])
        ar  = max(float(p[16]) * 5.0, 0.001)
        aalp = 0.1 + float(p[17]) * 5.9
        # Mod Env
        ma  = max(float(p[18]) * 2.0, 0.001)
        md  = max(float(p[19]) * 2.0, 0.001)
        ms  = float(p[20])
        mr  = max(float(p[21]) * 5.0, 0.001)
        m_d = float(p[22]) * 4000.0
        # Filter
        fcut = float(p[23])          # stays normalised; CSD handles 200..8k
        fres = min(float(p[24]) * 0.9, 0.89)
        ftyp = float(p[25])
        fenv = float(p[26]) * 4000.0
        flfo = float(p[27]) * 2000.0
        fkey = float(p[28])
        # LFO1
        l1r = 0.1 + float(p[29]) * 19.9
        l1p = float(p[30]) * 4.0
        l1a = float(p[31]) * 0.5
        l1w = float(p[32])
        # LFO2
        l2r = 0.1 + float(p[33]) * 19.9
        l2f = float(p[34]) * 2000.0
        l2w = float(p[35])
        l2d = float(p[36]) * 2.0
        # Reverb
        rvt = 0.1 + float(p[37]) * 9.9
        rvl = float(p[38]) * 0.7
        rvd = float(p[39])
        # Chorus
        chr_ = 0.1 + float(p[40]) * 9.9
        chd  = float(p[41]) * 0.02
        chm  = float(p[42])
        # Delay
        dlt = 0.01 + float(p[43]) * 0.99
        dlf = float(p[44]) * 0.9
        dlm = float(p[45])
        # Distortion
        did = float(p[46]) * 0.95
        dit = float(p[47])
        dim = float(p[48])
        # Master
        mv = 0.1 + float(p[49]) * 0.9
        mt = (float(p[50]) - 0.5) * 24.0
        l3r = 0.1 + float(p[51]) * 7.9

        freq = 440.0 * 2.0 ** ((self.midi_note - 69) / 12.0)
        note_dur = min(self.midi_duration, self.duration_sec - ar - 0.1)
        note_dur = max(note_dur, aa + ad + 0.01)
        total_dur = note_dur + ar + rvt * rvl + 0.2

        pvals = [
            o1_blend, o1_amp,  o1_detc,  o1_detf, o1_oct,
            o2_blend, o2_amp,  o2_detc,  o2_detf, o2_oct,
            m1, m2, mn,
            aa, ad, as_, ar, aalp,
            ma, md, ms, mr, m_d,
            fcut, fres, ftyp, fenv, flfo, fkey,
            l1r, l1p, l1a, l1w,
            l2r, l2f, l2w, l2d,
            rvt, rvl, rvd,
            chr_, chd, chm,
            dlt, dlf, dlm,
            did, dit, dim,
            mv, mt, l3r,
        ]
        assert len(pvals) == 52

        pfields_str = " ".join(f"{v:.5f}" for v in pvals)

        csd = _CSD.format(
            out="__OUTPUT__",
            sr=self.sample_rate,
            freq=f"{freq:.4f}",
            note_dur=f"{note_dur:.4f}",
            dur=f"{total_dur:.4f}",
            pfields=pfields_str,
        )

        with tempfile.TemporaryDirectory() as tdir:
            wav_path = os.path.join(tdir, "out.wav")
            csd_path = os.path.join(tdir, "score.csd")
            csd_final = csd.replace("__OUTPUT__", wav_path.replace("\\", "/"))

            with open(csd_path, "w", encoding="utf-8") as f:
                f.write(csd_final)

            cs = ctcsound.Csound()
            cs.setOption("-d")
            cs.setOption("--nodisplays")
            cs.setOption("-m 0")
            ret = cs.compileCsd(csd_path)
            if ret != 0:
                cs.reset()
                raise RuntimeError(f"Csound CSD compile error (code {ret})")
            cs.start()
            while cs.performKsmps() == 0:
                pass
            cs.cleanup()
            cs.reset()

            if not os.path.exists(wav_path):
                raise RuntimeError("Csound produced no output file.")
            audio = _read_wav_f32(wav_path, self.n_audio)

        return audio


def _read_wav_f32(path: str, n_audio: int) -> np.ndarray:
    from scipy.io import wavfile
    _, data = wavfile.read(path)
    if data.ndim > 1:
        data = data[:, 0]
    if data.dtype == np.float32 or data.dtype == np.float64:
        pcm = data.astype(np.float32)
    elif data.dtype == np.int16:
        pcm = data.astype(np.float32) / 32767.0
    else:
        pcm = data.astype(np.float32) / 2147483647.0
    n = len(pcm)
    return pcm[:n_audio] if n >= n_audio else np.pad(pcm, (0, n_audio - n))
