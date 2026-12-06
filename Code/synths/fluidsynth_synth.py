# -*- coding: utf-8 -*-
"""
synths/fluidsynth_synth.py
---------------------------
FluidSynth child class — 50-parameter SoundFont synthesizer.

Parameters come from two sources:
  A) MIDI CC values  (high-level, instantly audible)
  B) SF2 Generator overrides via fluid_synth_set_gen()
     (low-level, per-note synthesis parameters from the SF2 spec)

Parameter layout (all normalized [0, 1]):
  ── Note / Expression (5) ─────────────────────────────────────────────────
  0  note.velocity       MIDI velocity  0 → 127
  1  note.pitch_bend     pitch bend  0=−2 st / 0.5=center / 1=+2 st
                         (raw 0 / 8192 / 16383)
  2  cc.modulation       CC1   mod wheel  0 → 127
  3  cc.breath           CC2   breath controller  0 → 127
  4  cc.expression       CC11  expression  0 → 127
  ── Volume / Tone CCs (7) ─────────────────────────────────────────────────
  5  cc.volume           CC7   channel volume  0 → 127
  6  cc.balance          CC8   balance  0 → 127 (64=center)
  7  cc.pan              CC10  pan  0 → 127 (64=center)
  8  cc.brightness       CC74  filter cutoff / brightness  0 → 127
  9  cc.resonance        CC71  filter resonance  0 → 127
 10  cc.attack_time      CC73  envelope attack  0 → 127
 11  cc.release_time     CC72  envelope release  0 → 127
  ── Vibrato / LFO CCs (4) ────────────────────────────────────────────────
 12  cc.vib_rate         CC76  vibrato rate  0 → 127
 13  cc.vib_depth        CC77  vibrato depth  0 → 127
 14  cc.vib_delay        CC78  vibrato onset delay  0 → 127
 15  cc.portamento_time  CC5   portamento time  0 → 127
  ── Effects CCs (5) ──────────────────────────────────────────────────────
 16  cc.reverb           CC91  reverb send level  0 → 127
 17  cc.chorus           CC93  chorus send level  0 → 127
 18  cc.tremolo          CC92  tremolo depth  0 → 127
 19  cc.phaser           CC95  phaser depth  0 → 127
 20  cc.detune           CC94  detune / celeste depth  0 → 127
  ── SF2 Gen (29) — generator IDs as in FluidSynth's gen.h; each value is an
     OFFSET on the preset, (p − 0.5) × span, so p = 0.5 leaves the preset
     unchanged (see _GEN_MAP) ─────────────────────────────────────────────
 21  gen.vol_attack      Gen34  vol-env attack   (span 20000 timecents)
 22  gen.vol_hold        Gen35  vol-env hold     (span 17000 timecents)
 23  gen.vol_decay       Gen36  vol-env decay    (span 20000 timecents)
 24  gen.vol_sustain     Gen37  vol-env sustain  (span 1440 centibels)
 25  gen.vol_release     Gen38  vol-env release  (span 20000 timecents)
 26  gen.attenuation     Gen48  initial attenuation (span 960 centibels)
 27  gen.mod_attack      Gen26  mod-env attack   (span 20000 timecents)
 28  gen.mod_hold        Gen27  mod-env hold     (span 17000 timecents)
 29  gen.mod_decay       Gen28  mod-env decay    (span 20000 timecents)
 30  gen.mod_sustain     Gen29  mod-env sustain  (span 1000 × 0.1 %)
 31  gen.mod_release     Gen30  mod-env release  (span 20000 timecents)
 32  gen.filter_fc       Gen8   filter cutoff    (span 12000 cents)
 33  gen.filter_q        Gen9   filter Q         (span 960 centibels)
 34  gen.mod_env_flt     Gen11  mod env → cutoff (span 24000 cents)
 35  gen.mod_lfo_flt     Gen10  mod LFO → cutoff (span 24000 cents)
 36  gen.mod_lfo_freq    Gen22  mod LFO rate     (span 20500 cents)
 37  gen.mod_lfo_dly     Gen21  mod LFO delay    (span 17000 timecents)
 38  gen.vib_lfo_freq    Gen24  vib LFO rate     (span 20500 cents)
 39  gen.vib_lfo_dly     Gen23  vib LFO delay    (span 17000 timecents)
 40  gen.mod_lfo_pit     Gen5   mod LFO → pitch  (span 24000 cents)
 41  gen.vib_lfo_pit     Gen6   vib LFO → pitch  (span 24000 cents)
 42  gen.mod_env_pit     Gen7   mod env → pitch  (span 24000 cents)
 43  gen.coarse_tune     Gen51  coarse tune      (span 240 semitones)
 44  gen.fine_tune       Gen52  fine tune        (span 198 cents)
 45  gen.scale_tuning    Gen56  scale tuning     (span 1200 cents per key)
 46  gen.mod_lfo_vol     Gen13  mod LFO → volume (span 1920 centibels)
 47  gen.reverb_send     Gen16  reverb send      (span 1000 × 0.1 %)
 48  gen.chorus_send     Gen15  chorus send      (span 1000 × 0.1 %)
 49  gen.sample_start    Gen0   sample start     (span 32767 samples)

Requirements:
    pip install pyfluidsynth
    FluidSynth C library + a SoundFont (.sf2 file) must be present.
    Windows: https://github.com/FluidSynth/fluidsynth/releases  (DLL in PATH)
    Set FLUIDSYNTH_SF2 env var or pass soundfont_path to constructor.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from .base_synth import Synth

_PARAM_NAMES = [
    # Note/Expression CCs
    "note.velocity",    "note.pitch_bend",  "cc.modulation",    "cc.breath",        "cc.expression",
    # Volume/Tone CCs
    "cc.volume",        "cc.balance",       "cc.pan",           "cc.brightness",    "cc.resonance",
    "cc.attack_time",   "cc.release_time",
    # Vibrato CCs
    "cc.vib_rate",      "cc.vib_depth",     "cc.vib_delay",     "cc.portamento",
    # Effects CCs
    "cc.reverb",        "cc.chorus",        "cc.tremolo",       "cc.phaser",        "cc.detune",
    # SF2 Vol Envelope
    "gen.vol_attack",   "gen.vol_hold",     "gen.vol_decay",    "gen.vol_sustain",
    "gen.vol_release",  "gen.attenuation",
    # SF2 Mod Envelope
    "gen.mod_attack",   "gen.mod_hold",     "gen.mod_decay",    "gen.mod_sustain",  "gen.mod_release",
    # SF2 Filter
    "gen.filter_fc",    "gen.filter_q",     "gen.mod_env_flt",  "gen.mod_lfo_flt",
    # SF2 LFO
    "gen.mod_lfo_freq", "gen.mod_lfo_dly",  "gen.vib_lfo_freq", "gen.vib_lfo_dly",
    "gen.mod_lfo_pit",  "gen.vib_lfo_pit",
    # SF2 Pitch/Tuning
    "gen.mod_env_pit",  "gen.coarse_tune",  "gen.fine_tune",    "gen.scale_tuning",
    "gen.mod_lfo_vol",
    # SF2 Effect sends
    "gen.reverb_send",  "gen.chorus_send",  "gen.sample_start",
]
assert len(_PARAM_NAMES) == 50, len(_PARAM_NAMES)

# SF2 generator mapping: idx in _PARAM_NAMES -> (generator ID, span_min, span_max)
#
# Generator IDs follow enum fluid_gen_type in FluidSynth's include/fluidsynth/
# gen.h (the SoundFont 2.01 order); an ID shifted by one addresses another
# generator (e.g. 33 is the volume-envelope DELAY, 47 a fixed VELOCITY). The
# span columns are the designed ranges.
#
# Semantics: fluid_synth_set_gen() applies an OFFSET in the generator's native
# units on top of the preset's own value (FluidSynth API: "Apply an offset to
# a SoundFont generator on a MIDI channel"; the default offset is zero). Each
# parameter p in [0, 1] therefore maps to offset = (p - 0.5) * (max - min):
# the anchor p = 0.5 plays the preset unchanged, and the sweep covers a range
# as wide as the designed span, centred on the preset's value. FluidSynth
# clamps the summed value to the generator's legal range.
_GEN_MAP = {
    21: (34, -12000.0,  8000.0),    # GEN_VOLENVATTACK   (timecents)
    22: (35, -12000.0,  5000.0),    # GEN_VOLENVHOLD     (timecents)
    23: (36, -12000.0,  8000.0),    # GEN_VOLENVDECAY    (timecents)
    24: (37,      0.0,  1440.0),    # GEN_VOLENVSUSTAIN  (centibels attenuation)
    25: (38, -12000.0,  8000.0),    # GEN_VOLENVRELEASE  (timecents)
    26: (48,      0.0,   960.0),    # GEN_ATTENUATION    (centibels)
    27: (26, -12000.0,  8000.0),    # GEN_MODENVATTACK   (timecents)
    28: (27, -12000.0,  5000.0),    # GEN_MODENVHOLD     (timecents)
    29: (28, -12000.0,  8000.0),    # GEN_MODENVDECAY    (timecents)
    30: (29,      0.0,  1000.0),    # GEN_MODENVSUSTAIN  (0.1 %)
    31: (30, -12000.0,  8000.0),    # GEN_MODENVRELEASE  (timecents)
    32: ( 8,   1500.0, 13500.0),    # GEN_FILTERFC       (absolute cents)
    33: ( 9,      0.0,   960.0),    # GEN_FILTERQ        (centibels)
    34: (11, -12000.0, 12000.0),    # GEN_MODENVTOFILTERFC (cents)
    35: (10, -12000.0, 12000.0),    # GEN_MODLFOTOFILTERFC (cents)
    36: (22, -16000.0,  4500.0),    # GEN_MODLFOFREQ     (absolute cents)
    37: (21, -12000.0,  5000.0),    # GEN_MODLFODELAY    (timecents)
    38: (24, -16000.0,  4500.0),    # GEN_VIBLFOFREQ     (absolute cents)
    39: (23, -12000.0,  5000.0),    # GEN_VIBLFODELAY    (timecents)
    40: ( 5, -12000.0, 12000.0),    # GEN_MODLFOTOPITCH  (cents)
    41: ( 6, -12000.0, 12000.0),    # GEN_VIBLFOTOPITCH  (cents)
    42: ( 7, -12000.0, 12000.0),    # GEN_MODENVTOPITCH  (cents)
    43: (51,   -120.0,   120.0),    # GEN_COARSETUNE     (semitones)
    44: (52,    -99.0,    99.0),    # GEN_FINETUNE       (cents)
    45: (56,      0.0,  1200.0),    # GEN_SCALETUNE      (cents per key)
    46: (13,   -960.0,   960.0),    # GEN_MODLFOTOVOL    (centibels)
    47: (16,      0.0,  1000.0),    # GEN_REVERBSEND     (0.1 %)
    48: (15,      0.0,  1000.0),    # GEN_CHORUSSEND     (0.1 %)
    49: ( 0,      0.0, 32767.0),    # GEN_STARTADDROFS   (samples)
}

_SF2_DEFAULTS = [
    "C:/soundfonts/default.sf2",
    "C:/soundfonts/GeneralUser GS v1.471.sf2",
    "/usr/share/sounds/sf2/default.sf2",
    "/usr/share/soundfonts/default.sf2",
]


class FluidSynth(Synth):
    """
    50-parameter SoundFont synthesizer using FluidSynth.

    Exposes 21 MIDI CCs and 29 SF2 generator parameters.

    Args:
        midi_file:      Path to MIDI file.
        soundfont_path: Path to .sf2 file (falls back to FLUIDSYNTH_SF2 env var
                        or common system paths).
        sample_rate:    Sample rate in Hz (default 44100).
        duration_sec:   Clip length in seconds (default 3.0).
        bank, preset:   SoundFont bank/program selection (default 0, 0 =
                        "Piano 1" in sf_GMbank.sf2). Verified after every
                        selection; an absent preset raises instead of
                        falling back to the previous one. The second-preset
                        check uses program 48 "Strings".
        start_audio_driver: start FluidSynth's "file" audio driver before
                        reading the clip with get_samples(). pyfluidsynth's
                        start() runs that driver in a background thread on
                        the same synth, and its docs give get_samples() as
                        the alternative to start(); the repeatability check
                        traced the FluidSynth render noise to this
                        combination. Default False (offline rendering
                        through get_samples() only); True starts the
                        driver, as the repeatability check does.
        apply_generators: apply the 29 SF2 generator parameters through
                        fluid_synth_set_gen() as offsets on the preset
                        (see _GEN_MAP); fails loudly if FluidSynth rejects
                        or does not store a value. Default True; False
                        leaves every generator at the preset's own value.
        legacy_pitch_bend: send the value through pyfluidsynth's own +8192
                        offset, so the anchor plays +2 semitones (B4) and
                        p > 0.5 is clipped. Default False: the bend is
                        centred at the anchor, set through
                        fluid_synth_pitch_bend() and read back.
        The repeatability check (14_fluidsynth_repeat_check.py) uses
        start_audio_driver=True, apply_generators=False,
        legacy_pitch_bend=True.
    """

    def __init__(self, midi_file: str, soundfont_path: str | None = None,
                 sample_rate: int = 44100, duration_sec: float = 3.0,
                 bank: int = 0, preset: int = 0,
                 start_audio_driver: bool = False,
                 apply_generators: bool = True,
                 legacy_pitch_bend: bool = False) -> None:
        _patch_fluidsynth_path()
        try:
            import fluidsynth as _fs  # noqa: F401
        except (ImportError, OSError) as e:
            raise RuntimeError(
                "FluidSynth C library not found.\n"
                "Tried common Windows paths. Ensure FluidSynth is installed and\n"
                "its bin\\ folder is on PATH, then restart your terminal.\n"
                f"(original error: {e})"
            ) from e
        super().__init__(midi_file, sample_rate, duration_sec)
        self._sf2    = _resolve_sf2(soundfont_path)
        self._bank   = bank
        self._preset = preset
        self._start_driver = start_audio_driver
        self._apply_gens   = apply_generators
        self._legacy_bend  = legacy_pitch_bend

    @property
    def n_parameters(self) -> int:
        return 50

    @property
    def parameter_names(self) -> list[str]:
        return _PARAM_NAMES

    def render(self, parameters: np.ndarray) -> np.ndarray:
        self.validate_parameters(parameters)
        import fluidsynth as _fs

        p = parameters.astype(np.float64)

        # ── Denormalize note/CC params ─────────────────────────────────────
        velocity    = max(1, int(p[0] * 127))
        # Raw 14-bit pitch-bend value: p = 0 -> 0 (-2 st), 0.5 -> 8192 (centre,
        # no bend), 1 -> 16383 (+2 st). Passing int(p * 16383) to pyfluidsynth's
        # pitch_bend() instead would add its own 8192 and clip at 16383: p = 0.5
        # would bend the note +2 st (B4) and every p > 0.5 give the same clip.
        pitch_raw   = min(16383, int(round(float(p[1]) * 16384)))

        cc_map = {
            1:  int(p[2]  * 127),   # modulation
            2:  int(p[3]  * 127),   # breath
            11: int(p[4]  * 127),   # expression
            7:  int(p[5]  * 127),   # volume
            8:  int(p[6]  * 127),   # balance
            10: int(p[7]  * 127),   # pan
            74: int(p[8]  * 127),   # brightness
            71: int(p[9]  * 127),   # resonance
            73: int(p[10] * 127),   # attack
            72: int(p[11] * 127),   # release
            76: int(p[12] * 127),   # vib rate
            77: int(p[13] * 127),   # vib depth
            78: int(p[14] * 127),   # vib delay
            5:  int(p[15] * 127),   # portamento time
            91: int(p[16] * 127),   # reverb
            93: int(p[17] * 127),   # chorus
            92: int(p[18] * 127),   # tremolo
            95: int(p[19] * 127),   # phaser
            94: int(p[20] * 127),   # detune
        }

        # ── SF2 generator offsets (zero at the anchor p = 0.5) ────────────
        gen_values: dict[int, float] = {}
        for pidx, (gen_num, g_min, g_max) in _GEN_MAP.items():
            gen_values[gen_num] = (float(p[pidx]) - 0.5) * (g_max - g_min)

        # ── Render ────────────────────────────────────────────────────────
        try:
            fs = _fs.Synth(gain=0.7, samplerate=float(self.sample_rate))
            if self._start_driver:
                fs.start(driver="file")
        except Exception as exc:
            raise RuntimeError(
                f"FluidSynth failed to start — ensure the FluidSynth C library "
                f"is installed and in PATH. Error: {exc}"
            ) from exc

        try:
            sfid = fs.sfload(self._sf2)
            if sfid == -1:
                raise RuntimeError(f"Failed to load SoundFont: {self._sf2}")
            _select_program(fs, 0, sfid, self._bank, self._preset)

            # Apply MIDI CCs
            for cc_num, cc_val in cc_map.items():
                fs.cc(0, cc_num, cc_val)

            # Pitch bend
            if self._legacy_bend:      # archived configuration (script 14 only)
                fs.pitch_bend(0, int(p[1] * 16383))
            else:
                _set_pitch_bend(fs, 0, pitch_raw)

            # Apply SF2 generator offsets (only when requested; see __init__)
            if self._apply_gens:
                _apply_generators(fs, 0, gen_values)

            # Render: note-on → samples → note-off → release tail
            note_s = int(self.midi_duration * self.sample_rate)
            rel_s  = min(int(2.5 * self.sample_rate), self.n_audio - note_s)
            total_s = min(note_s + rel_s, self.n_audio)

            fs.noteon(0, self.midi_note, velocity)
            buf_note = fs.get_samples(note_s)
            fs.noteoff(0, self.midi_note)
            buf_rel  = fs.get_samples(max(rel_s, 1))

        finally:
            fs.delete()

        # get_samples → interleaved stereo int16; take left channel
        left_note = np.frombuffer(buf_note, dtype=np.int16)[0::2].astype(np.float32)
        left_rel  = np.frombuffer(buf_rel,  dtype=np.int16)[0::2].astype(np.float32)
        raw = np.concatenate([left_note, left_rel]) / 32767.0

        if len(raw) >= self.n_audio:
            return raw[:self.n_audio]
        return np.pad(raw, (0, self.n_audio - len(raw))).astype(np.float32)


    def preset_name(self) -> str:
        """Name of the selected SoundFont preset (bank, program), read from
        the SoundFont through FluidSynth. Loads the SoundFont and selects the
        program exactly as render() does, but plays no note."""
        import fluidsynth as _fs
        fs = _fs.Synth(gain=0.7, samplerate=float(self.sample_rate))
        try:
            sfid = fs.sfload(self._sf2)
            if sfid == -1:
                raise RuntimeError(f"Failed to load SoundFont: {self._sf2}")
            _select_program(fs, 0, sfid, self._bank, self._preset)
            name = fs.sfpreset_name(sfid, self._bank, self._preset)
        finally:
            fs.delete()
        return name or "?"

    def describe(self) -> str:
        """One header line for the run logs: rendering mode, generator mode
        and the verified preset (selected as render() selects it; no note is
        played). Raises if the preset cannot be selected."""
        return (f"{'audio driver STARTED (repeatability-check configuration)' if self._start_driver else 'offline rendering (no audio driver)'}; "
                f"generators {'applied as offsets' if self._apply_gens else 'NOT applied'}; "
                f"pitch bend {'LEGACY (+2 st at the anchor, repeatability-check configuration)' if self._legacy_bend else 'centred at the anchor'}; "
                f"SF2 bank {self._bank}, program {self._preset} '{self.preset_name()}' "
                f"({Path(self._sf2).name})")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _select_program(fs, channel: int, sfid: int, bank: int, preset: int) -> None:
    """Select (bank, preset) on the channel and verify it, failing loudly.

    fluid_synth_program_select() returns -1 for a bank/program the SoundFont
    does not contain and leaves the channel on its previous preset, so an
    unchecked call would silently play the wrong instrument."""
    rc = fs.program_select(channel, sfid, bank, preset)
    got = tuple(fs.program_info(channel))
    if rc != 0 or got != (sfid, bank, preset):
        raise RuntimeError(f"FluidSynth could not select bank {bank}, program "
                           f"{preset} (return code {rc}; channel {channel} is on "
                           f"(sfont, bank, program) = {got})")


def _apply_generators(fs, channel: int, gen_values: dict[int, float]) -> None:
    """Apply each SF2 generator offset with fluid_synth_set_gen() and read it
    back with fluid_synth_get_gen(); raise if FluidSynth rejects a value or
    does not store it.

    The loaded library is pyfluidsynth's module attribute `_fl` (a ctypes
    CDLL); `fluidsynth.lib` is only the DLL *path string* in pyfluidsynth
    1.3.x. Failures stop the render instead of passing silently."""
    import fluidsynth as _fs_mod
    lib = getattr(_fs_mod, "_fl", None)
    if lib is None or not hasattr(lib, "fluid_synth_set_gen"):
        raise RuntimeError("pyfluidsynth does not expose the FluidSynth library "
                           "as fluidsynth._fl; cannot apply SF2 generators.")
    set_gen = lib.fluid_synth_set_gen
    set_gen.restype = ctypes.c_int
    set_gen.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    get_gen = lib.fluid_synth_get_gen
    get_gen.restype = ctypes.c_float
    get_gen.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    for gen_num, value in gen_values.items():
        if set_gen(fs.synth, channel, gen_num, ctypes.c_float(value)) != 0:
            raise RuntimeError(f"fluid_synth_set_gen rejected generator {gen_num} = {value}")
        stored = float(get_gen(fs.synth, channel, gen_num))
        if abs(stored - value) > 1e-3 * max(1.0, abs(value)):
            raise RuntimeError(f"generator {gen_num}: set {value}, FluidSynth stored {stored}")


def _set_pitch_bend(fs, channel: int, raw: int) -> None:
    """Set the raw 14-bit pitch-bend value (0..16383, centre 8192) with
    fluid_synth_pitch_bend() and read it back with fluid_synth_get_pitch_bend();
    raise if FluidSynth rejects or does not store it.

    The C function is called directly: pyfluidsynth's Synth.pitch_bend()
    adds 8192 to its argument (an offset convention, not the raw value)."""
    if not 0 <= raw <= 16383:
        raise ValueError(f"pitch bend {raw} outside 0..16383")
    import fluidsynth as _fs_mod
    lib = getattr(_fs_mod, "_fl", None)
    if lib is None or not hasattr(lib, "fluid_synth_get_pitch_bend"):
        raise RuntimeError("pyfluidsynth does not expose the FluidSynth library "
                           "as fluidsynth._fl; cannot set the pitch bend.")
    setter = lib.fluid_synth_pitch_bend
    setter.restype = ctypes.c_int
    setter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    getter = lib.fluid_synth_get_pitch_bend
    getter.restype = ctypes.c_int
    getter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    if setter(fs.synth, channel, raw) != 0:
        raise RuntimeError(f"fluid_synth_pitch_bend rejected {raw}")
    got = ctypes.c_int(-1)
    if getter(fs.synth, channel, ctypes.byref(got)) != 0 or got.value != raw:
        raise RuntimeError(f"pitch bend: set {raw}, FluidSynth stored {got.value}")


def _patch_fluidsynth_path() -> None:
    """Prepend common Windows FluidSynth bin dirs to os.environ PATH so
    ctypes.util.find_library can locate libfluidsynth-3.dll before import."""
    candidates = [
        r"C:\FluidSynth\bin",
        r"C:\Program Files\FluidSynth\bin",
        r"C:\Program Files (x86)\FluidSynth\bin",
        r"C:\tools\fluidsynth\bin",
    ]
    current = os.environ.get("PATH", "")
    additions = [c for c in candidates if Path(c).is_dir() and c not in current]
    if additions:
        os.environ["PATH"] = ";".join(additions) + ";" + current


def _resolve_sf2(path: str | None) -> str:
    if path and Path(path).exists():
        return str(path)
    env = os.environ.get("FLUIDSYNTH_SF2")
    if env and Path(env).exists():
        return env
    for candidate in _SF2_DEFAULTS:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(
        "No SoundFont (.sf2) file found.\n"
        "  Option 1: FluidSynth(midi_file, soundfont_path='path/to/file.sf2')\n"
        "  Option 2: set env var FLUIDSYNTH_SF2=path/to/file.sf2"
    )
