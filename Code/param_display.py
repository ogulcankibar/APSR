# -*- coding: utf-8 -*-
"""
param_display.py
----------------
Readable display names for the code-level parameter identifiers, used by all
figure-generating scripts (01/02/03/04). CSV files keep the raw identifiers
for traceability; only figure labels are prettified (broader readable terms
instead of raw code-based names in all paper visuals).

    >>> pretty("adsr1.release")   -> "env-1 release"
    >>> pretty("mm.lfo1_vco2p")   -> "mod: LFO-1 -> osc-2 pitch"
    >>> pretty("cc.expression")   -> "expression (CC)"
"""

from __future__ import annotations

import re

# module prefix -> readable module label ("" = drop the module label)
_MODULES = {
    # TorchSynth
    "adsr1":     "env-1",
    "adsr2":     "env-2",
    "lfo1_amp":  "LFO-1 level env",
    "lfo2_amp":  "LFO-2 level env",
    "lfo1_rate": "LFO-1 rate env",
    "lfo2_rate": "LFO-2 rate env",
    "vco1":      "osc-1",
    "vco2":      "osc-2",
    "mixer":     "mixer",
    # Pyo / Pedalboard / Csound
    "amp":    "amp env",
    "mod":    "mod env",
    "osc1":   "osc-1",
    "osc2":   "osc-2",
    "flt":    "filter",
    "del":    "delay",
    "cho":    "chorus",
    "rev":    "reverb",
    "dist":   "distortion",
    "mix":    "mixer",
    "master": "master",
    "lfo1":   "LFO-1",
    "lfo2":   "LFO-2",
    # FluidSynth
    "note": "note",
    # FM and additive sources in the Pedalboard frame
    "fm":  "FM",
    "add": "additive",
}

# field -> readable field label (fallback: underscores -> spaces)
_FIELDS = {
    "release":       "release",
    "attack":        "attack",
    "decay":         "decay",
    "sustain":       "sustain",
    "alpha":         "curve",
    "frequency":     "frequency",
    "initial_phase": "initial phase",
    "mod_depth":     "mod depth",
    "tuning":        "tuning",
    "shape":         "shape",
    "sin":           "sine mix",
    "tri":           "triangle mix",
    "saw":           "saw mix",
    "rsaw":          "rev-saw mix",
    "sqr":           "square mix",
    "vco1":          "osc-1 level",
    "vco2":          "osc-2 level",
    "noise":         "noise level",
    "type":          "type",
    "mode":          "mode",
    "cutoff":        "cutoff",
    "resonance":     "resonance",
    "env_depth":     "env depth",
    "key_follow":    "key follow",
    "lfo2_depth":    "LFO-2 depth",
    "amp_depth":     "amp depth",
    "pitch_depth":   "pitch depth",
    "time":          "time",
    "feedback":      "feedback",
    "filter":        "tone filter",
    "filter_hz":     "tone filter",
    "pre_delay":     "pre-delay",
    "room_size":     "room size",
    "size":          "room size",
    "damp":          "damping",
    "wet":           "wet mix",
    "level":         "level",
    "width":         "width",
    "centre_delay":  "centre delay",
    "depth":         "depth",
    "rate":          "rate",
    "drive":         "drive",
    "drive_db":      "drive",
    "tone":          "tone",
    "slope":         "slope",
    "input_gain":    "input gain",
    "detune_c":      "detune (coarse)",
    "detune_f":      "detune (fine)",
    "octave":        "octave",
    "wave":          "waveform",
    "amplitude":     "level",
    "volume":        "volume",
    "tune":          "tune",
    "phaser_mix":    "phaser mix",
    "lfo3_rate":     "LFO-3 rate",
    "delay":         "onset delay",
    "pitch_bend":    "pitch bend",
    # FM and additive sources
    "ratio":         "ratio",
    "fine":          "fine ratio",
    "index":         "index",
    "env_attack":    "index-env attack",
    "env_decay":     "index-env decay",
    "env_sustain":   "index-env sustain",
    "env_release":   "index-env release",
    "partials":      "partials",
    "tilt":          "spectral tilt",
    "even":          "even partials",
    "inharm":        "inharmonicity",
    "decay_tilt":    "decay tilt",
    "detune":        "detune",
}

# FluidSynth: full-name map (CC controllers + SF2 generator overrides)
_FLUID = {
    "cc.attack_time":   "attack time (CC)",
    "cc.balance":       "stereo balance (CC)",
    "cc.breath":        "breath (CC)",
    "cc.brightness":    "brightness (CC)",
    "cc.chorus":        "chorus send (CC)",
    "cc.detune":        "detune (CC)",
    "cc.expression":    "expression (CC)",
    "cc.modulation":    "modulation wheel (CC)",
    "cc.pan":           "pan (CC)",
    "cc.phaser":        "phaser (CC)",
    "cc.portamento":    "portamento (CC)",
    "cc.release_time":  "release time (CC)",
    "cc.resonance":     "resonance (CC)",
    "cc.reverb":        "reverb send (CC)",
    "cc.tremolo":       "tremolo (CC)",
    "cc.vib_delay":     "vibrato delay (CC)",
    "cc.vib_depth":     "vibrato depth (CC)",
    "cc.vib_rate":      "vibrato rate (CC)",
    "gen.attenuation":  "attenuation (SF2)",
    "gen.chorus_send":  "chorus send (SF2)",
    "gen.coarse_tune":  "coarse tune (SF2)",
    "gen.filter_fc":    "filter cutoff (SF2)",
    "gen.filter_q":     "filter Q (SF2)",
    "gen.fine_tune":    "fine tune (SF2)",
    "gen.mod_attack":   "mod-env attack (SF2)",
    "gen.mod_decay":    "mod-env decay (SF2)",
    "gen.mod_env_flt":  "mod-env to filter (SF2)",
    "gen.mod_env_pit":  "mod-env to pitch (SF2)",
    "gen.mod_hold":     "mod-env hold (SF2)",
    "gen.mod_lfo_dly":  "mod-LFO delay (SF2)",
    "gen.mod_lfo_flt":  "mod-LFO to filter (SF2)",
    "gen.mod_lfo_freq": "mod-LFO rate (SF2)",
    "gen.mod_lfo_pit":  "mod-LFO to pitch (SF2)",
    "gen.mod_lfo_vol":  "mod-LFO to volume (SF2)",
    "gen.mod_release":  "mod-env release (SF2)",
    "gen.mod_sustain":  "mod-env sustain (SF2)",
    "gen.reverb_send":  "reverb send (SF2)",
    "gen.sample_start": "sample start (SF2)",
    "gen.scale_tuning": "scale tuning (SF2)",
    "gen.vib_lfo_dly":  "vib-LFO delay (SF2)",
    "gen.vib_lfo_freq": "vib-LFO rate (SF2)",
    "gen.vib_lfo_pit":  "vib-LFO to pitch (SF2)",
    "gen.vol_attack":   "vol-env attack (SF2)",
    "gen.vol_decay":    "vol-env decay (SF2)",
    "gen.vol_hold":     "vol-env hold (SF2)",
    "gen.vol_release":  "vol-env release (SF2)",
    "gen.vol_sustain":  "vol-env sustain (SF2)",
    "note.pitch_bend":  "pitch bend",
    "note.velocity":    "velocity",
    "cc.volume":        "volume (CC)",
}

# TorchSynth modulation-matrix routings: mm.<src>_<dst><a|p>
_MM_RE  = re.compile(r"^mm\.(adsr1|adsr2|lfo1|lfo2)_(vco1|vco2|noise)(a|p)$")
_MM_SRC = {"adsr1": "env-1", "adsr2": "env-2", "lfo1": "LFO-1", "lfo2": "LFO-2"}
_MM_DST = {"vco1": "osc-1", "vco2": "osc-2", "noise": "noise"}
_MM_TGT = {"a": "amp", "p": "pitch"}


def pretty(name: str) -> str:
    """Readable display label for a code-level parameter identifier."""
    if name in _FLUID:
        return _FLUID[name]
    m = _MM_RE.match(name)
    if m:
        return f"mod: {_MM_SRC[m.group(1)]} → {_MM_DST[m.group(2)]} {_MM_TGT[m.group(3)]}"
    if "." not in name:
        return name.replace("_", " ")
    mod, field = name.split(".", 1)
    mod_lbl   = _MODULES.get(mod, mod)
    field_lbl = _FIELDS.get(field, field.replace("_", " "))
    return f"{mod_lbl} {field_lbl}".strip()


def pretty_list(names: list[str]) -> list[str]:
    """Prettify a list, keeping labels unique (categorical axes must not merge
    two parameters that happen to share a display label)."""
    out: list[str] = []
    seen: dict[str, int] = {}
    for n in names:
        lbl = pretty(n)
        if lbl in seen:
            seen[lbl] += 1
            lbl = lbl + " " * seen[lbl]
        else:
            seen[lbl] = 0
        out.append(lbl)
    return out


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tests = ["adsr1.release", "lfo1_amp.attack", "mm.lfo1_vco2p", "vco2.tuning",
             "mixer.vco1", "amp.release", "flt.type", "del.mix", "master.tune",
             "cc.expression", "gen.mod_sustain", "note.pitch_bend",
             "osc1.detune_c", "cho.centre_delay", "rev.pre_delay"]
    for t in tests:
        print(f"  {t:<18} -> {pretty(t)}")
