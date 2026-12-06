# -*- coding: utf-8 -*-
"""
conditioning.py
---------------
Standardised trigger configuration and signal conditioning for the
sensitivity / time-series variance framework.

Standard trigger:
    Pitch    : A4  (MIDI note 69, f0 = 440 Hz)
    Velocity : 64  (as encoded in A_note_440Hz.mid)
    Note len : 1.0 s note-on inside a 3.0 s clip (2.0 s release/decay tail)
    Clip len : 3.0 s at 48 kHz  ->  144,000 samples
    Second pitch: 01/02 --note 45 (A2) or 81 (A5) use
    copies of the trigger file with only the note changed (TRIGGER_FILES);
    their outputs carry the suffix _n45 / _n81.

Signal conditioning:
    Every rendered clip is normalised to -23 LUFS integrated loudness
    (EBU R128 / ITU-R BS.1770) BEFORE any feature extraction or variance
    computation. Near-silent clips (integrated loudness below -70 LUFS,
    the BS.1770 gating threshold) are passed through unmodified.
    Fallback when pyloudnorm is unavailable: global RMS normalisation.

Velocity audit:
    - base_synth.load_midi_events parses note & duration only; NO backend
      receives MIDI velocity from the file.
    - TorchSynth Voice: no velocity input exists (keyboard params are
      pitch + duration only).
    - Pyo / Pedalboard / Csound: velocity not consumed; output level is set
      by their own amp/mixer parameters.
    - FluidSynth: velocity is synthesis parameter index 0 ("note.velocity").
      Under this framework it is PINNED to 64/127 (the standard striking
      force) and EXCLUDED from sensitivity analysis (trigger property, like
      TorchSynth's MIDI keyboard parameters).
    - FluidSynth: "cc.volume" (MIDI CC 7) is a pure master-gain control; it
      is PINNED to 64/127 and EXCLUDED as well
      -> FluidSynth analyses N=48 of 50 parameters.
      Use `baseline_vector()` / `active_parameter_indices()`.
    - Not-connected parameters: see NOT_CONNECTED;
      Pyo 51 of 56, Pedalboard 55 of 56, Csound 48 of 52 analysed.

Note length: the 1.0 s note holds for TorchSynth and FluidSynth; Pyo and
Pedalboard shorten it to fit the release, Csound never releases it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# ── Standard trigger constants ─────────────────────────────────────────────────
SAMPLE_RATE       = 48_000
CLIP_SEC          = 3.0
N_AUDIO           = int(SAMPLE_RATE * CLIP_SEC)      # 144,000 samples
# Analysed length (shorter-tail check). Every clip is still RENDERED
# for CLIP_SEC, so each wrapper keeps its canonical note length (Pyo,
# Pedalboard and Csound derive it from the clip length); condition_clip then
# keeps only the first ANALYSIS_SAMPLES before loudness normalisation.
# Synthesis is causal, so these samples equal those of a shorter render with
# the canonical note. Default: the whole clip (canonical runs unchanged).
ANALYSIS_SAMPLES  = N_AUDIO
MIDI_NOTE         = 69                                # A4
F0_HZ             = 440.0
NOTE_DURATION_SEC = 1.0                               # note-on length in the file
VELOCITY          = 64                                # standard striking force
VELOCITY_NORM     = VELOCITY / 127.0                  # ≈ 0.5039

MIDI_DIR  = Path(__file__).parent / "data" / "00_MIDI_FILES"
MIDI_FILE = str(MIDI_DIR / "A_note_440Hz.mid")

# Second-pitch triggers. Each file is a copy of
# MIDI_FILE with only the note number changed (same 1.0 s note, velocity 64,
# program 0, tempo and resolution), written by 17_make_trigger_midi.py.
# 01/02 select one with --note; a non-standard note adds the suffix _n<note>.
TRIGGER_FILES: dict[int, str] = {
    MIDI_NOTE: MIDI_FILE,
    45: str(MIDI_DIR / "A2_note_110Hz.mid"),   # A2, 110 Hz
    81: str(MIDI_DIR / "A5_note_880Hz.mid"),   # A5, 880 Hz
}


def midi_file_for(note: int) -> str:
    """Trigger MIDI file for `note` (one of TRIGGER_FILES). Fails loudly if
    the file has not been generated yet."""
    if note not in TRIGGER_FILES:
        raise ValueError(f"No trigger file defined for MIDI note {note}; "
                         f"choose one of {sorted(TRIGGER_FILES)}.")
    path = TRIGGER_FILES[note]
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Trigger file for note {note} is missing: {path}\n"
            f"  Create it first: python 17_make_trigger_midi.py")
    return path


def note_suffix(note: int) -> str:
    """Output-name tag for a trigger note: '' for the standard A4, else '_n<note>'."""
    return "" if note == MIDI_NOTE else f"_n{note}"

# Parameters that are trigger/level properties, not synthesis parameters:
# pinned in every baseline vector and excluded from analysis.
TRIGGER_PINNED: dict[str, float] = {
    "note.velocity": VELOCITY_NORM,   # FluidSynth trigger property (striking force)
    "cc.volume":     64.0 / 127.0,    # FluidSynth master volume, a pure master-gain
                                      # control that
                                      # only scales output level; pinned to the CC-64
                                      # midpoint. FluidSynth analyses N=48 of 50.
}

# Parameters that a wrapper exposes but never passes to its synthesis code
# (found by reading every render(): computed and then unused, or never read).
# They score exactly zero in both tests by construction, so they are excluded
# from analysis like the trigger-pinned controls. Analysed: Pyo 51 of 56,
# Pedalboard 55 of 56, Csound 48 of 52. 01/02 --refinalize drop them from the existing
# checkpoints without rendering; 03 refuses result files that still hold them.
NOT_CONNECTED: dict[str, frozenset[str]] = {
    "pyo": frozenset({
        "amp.alpha",        # p[17] never read
        "flt.lfo2_depth",   # f_lfo never used (LFO 2 acts through lfo2.flt_depth)
        "rev.pre_delay",    # rv_pre not passed to Freeverb
        "cho.rate",         # ch_rate not passed (pyo.Chorus has no rate input)
        "del.filter",       # p[49] never read
    }),
    "pedalboard": frozenset({
        "lfo2.flt_depth",   # l2_flt never used (LFO 2 acts through flt.lfo2_depth)
    }),
    "csound": frozenset({
        "amp.alpha",        # p21 -> iaalp, unused (linsegr is linear)
        "mod.depth",        # p26 -> imdepth, unused
        "lfo2.flt_depth",   # p38 -> il2flt, unused (LFO 2 acts through flt.lfo2_depth)
        "rev.damp",         # p43 -> irvdamp, unused (the reverb opcode has no damping)
    }),
}

_BACKEND_OF_CLASS = {"TorchSynth": "torchsynth", "PyoSynth": "pyo",
                     "PedalboardSynth": "pedalboard", "CsoundSynth": "csound",
                     "FluidSynth": "fluidsynth",
                     # FM and additive sources in the Pedalboard frame
                     "PedalboardFMSynth": "pedalboard_fm",
                     "PedalboardAdditiveSynth": "pedalboard_add"}


def backend_key(synth) -> str:
    """Backend name ('pyo', 'csound', ...) of a wrapper instance; '' if unknown."""
    return _BACKEND_OF_CLASS.get(type(synth).__name__, "")


def is_excluded(backend: str, name: str) -> bool:
    """True for a parameter that is not analysed on `backend`: trigger-pinned
    (FluidSynth velocity and volume) or not connected (NOT_CONNECTED)."""
    return name in TRIGGER_PINNED or name in NOT_CONNECTED.get(backend, frozenset())


def drop_excluded(backend: str, rows: list[dict], key: str = "param_name") -> list[dict]:
    """Remove the rows of excluded parameters and say which were removed."""
    kept = [r for r in rows if not is_excluded(backend, r[key])]
    gone = sorted(r[key] for r in rows if is_excluded(backend, r[key]))
    if gone:
        print(f"  Excluded (not analysed, see conditioning.py): {', '.join(gone)}")
    return kept

# ── Loudness normalisation constants ───────────────────────────────────────────
LUFS_TARGET       = -23.0    # EBU R128 broadcast reference
SILENCE_GATE_LUFS = -70.0    # BS.1770 absolute gate; below -> pass through
RMS_FALLBACK      = 0.1      # target RMS when pyloudnorm is unavailable

SEED = 42

# ── pyloudnorm setup ───────────────────────────────────────────────────────────

try:
    import pyloudnorm as _pyln
    _METER = _pyln.Meter(SAMPLE_RATE)      # K-weighted BS.1770 meter
    NORM_METHOD = f"EBU R128 ({LUFS_TARGET:.0f} LUFS)"
except ImportError:                        # pragma: no cover
    _pyln  = None
    _METER = None
    NORM_METHOD = f"RMS fallback (target={RMS_FALLBACK})"


# ── Conditioning functions ─────────────────────────────────────────────────────

def ensure_length(audio: np.ndarray, n_samples: int = N_AUDIO) -> np.ndarray:
    """Pad with zeros or trim so the clip is exactly n_samples long.
    Point-by-point time-series variance requires identical lengths."""
    audio = np.asarray(audio)
    if len(audio) == n_samples:
        return audio
    if len(audio) > n_samples:
        return audio[:n_samples]
    return np.pad(audio, (0, n_samples - len(audio)))


def normalise_lufs(audio: np.ndarray) -> np.ndarray:
    """Normalise a mono clip to LUFS_TARGET integrated loudness (float64 out).
    Near-silent clips (below SILENCE_GATE_LUFS) pass through unmodified."""
    audio = np.asarray(audio, dtype=np.float64)
    if _pyln is not None:
        try:
            loudness = _METER.integrated_loudness(audio[:, np.newaxis])
        except Exception:
            loudness = float("nan")
        if np.isfinite(loudness) and loudness > SILENCE_GATE_LUFS:
            audio = _pyln.normalize.loudness(
                audio[:, np.newaxis], loudness, LUFS_TARGET)[:, 0]
    else:
        rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
        if rms > 1e-6:
            audio = audio * (RMS_FALLBACK / rms)
    return audio


def condition_clip(audio: np.ndarray, normalise: bool = True) -> np.ndarray:
    """Full conditioning stage: exact length, then -23 LUFS normalisation.
    Apply to EVERY rendered clip before any analysis.

    normalise=False (ablation) skips the loudness stage but keeps
    the exact-length guarantee that the per-cell variance computation needs.

    The exact length is ANALYSIS_SAMPLES: the whole clip unless
    set_analysis_seconds() shortened it."""
    audio = ensure_length(audio, ANALYSIS_SAMPLES)
    return normalise_lufs(audio) if normalise else np.asarray(audio, dtype=np.float64)


def set_analysis_seconds(seconds: float) -> int:
    """Analyse only the first `seconds` of every rendered clip.
    Rendering is unchanged (CLIP_SEC), so every wrapper keeps its canonical
    note length. Returns the analysed number of samples."""
    global ANALYSIS_SAMPLES
    if not (0.1 <= seconds <= CLIP_SEC):
        raise ValueError(f"analysis length must be in [0.1, {CLIP_SEC}] s, got {seconds}")
    ANALYSIS_SAMPLES = int(round(seconds * SAMPLE_RATE))
    return ANALYSIS_SAMPLES


# ── Baseline / parameter-space helpers ─────────────────────────────────────────

def baseline_vector(synth, anchor: float = 0.5) -> np.ndarray:
    """Baseline vector with every analysed parameter at `anchor` (default the
    mid-range 0.5) and trigger-pinned parameters at their standard values
    (FluidSynth note.velocity / cc.volume -> 64/127, regardless of anchor;
    anchors other than 0.5 are the anchor ablation)."""
    base = np.full(synth.n_parameters, anchor, dtype=np.float32)
    for i, name in enumerate(synth.parameter_names):
        if name in TRIGGER_PINNED:
            base[i] = TRIGGER_PINNED[name]
    return base


def active_parameter_indices(synth) -> list[int]:
    """Indices of parameters subject to analysis: trigger-pinned and
    not-connected parameters excluded. TorchSynth 76 of 76, Pyo 51 of 56,
    Pedalboard 55 of 56, Csound 48 of 52, FluidSynth 48 of 50."""
    key = backend_key(synth)
    return [i for i, name in enumerate(synth.parameter_names)
            if not is_excluded(key, name)]


# ── MIDI trigger verification ──────────────────────────────────────────────────

def load_midi_trigger(midi_file: str = MIDI_FILE,
                      expect_note: int = MIDI_NOTE) -> tuple[int, float, int]:
    """Parse (note, duration_sec, velocity) of the first note in the file
    and verify it against the standard trigger constants (note against
    `expect_note`, for the second-pitch runs). Emits a console warning on
    any mismatch; returns the parsed values."""
    import mido
    mid = mido.MidiFile(midi_file)
    tpb = mid.ticks_per_beat
    current_tempo = 500_000
    note_on: dict[int, tuple[int, int, int]] = {}   # note -> (tick, tempo, vel)

    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                current_tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                note_on[msg.note] = (abs_tick, current_tempo, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                # note_off events may carry a non-zero release velocity;
                # base_synth's velocity==0 check misses those and silently
                # falls back to its (69, 1.0) defaults for this very file.
                if msg.note in note_on:
                    tick0, tempo, vel = note_on[msg.note]
                    import mido as _m
                    dur = _m.tick2second(abs_tick - tick0, tpb, tempo)
                    _verify_trigger(msg.note, dur, vel, expect_note)
                    return msg.note, dur, vel

    raise ValueError(f"No complete note-on/off pair found in {midi_file}")


def _verify_trigger(note: int, duration: float, velocity: int,
                    expect_note: int = MIDI_NOTE) -> None:
    problems = []
    if note != expect_note:
        problems.append(f"note {note} != expected {expect_note}")
    if abs(duration - NOTE_DURATION_SEC) > 1e-3:
        problems.append(f"note duration {duration:.3f}s != standard {NOTE_DURATION_SEC}s")
    if velocity != VELOCITY:
        problems.append(f"velocity {velocity} != standard {VELOCITY}")
    if problems:
        print("  [conditioning WARNING] MIDI trigger deviates from standard: "
              + "; ".join(problems))


if __name__ == "__main__":
    note, dur, vel = load_midi_trigger()
    print(f"Trigger  : note={note} (A4=69), duration={dur:.3f}s, velocity={vel}")
    print(f"Clip     : {CLIP_SEC}s @ {SAMPLE_RATE} Hz = {N_AUDIO} samples")
    print(f"Loudness : {NORM_METHOD}, gate {SILENCE_GATE_LUFS} LUFS")
    print(f"Pinned   : {TRIGGER_PINNED}")
