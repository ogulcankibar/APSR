# -*- coding: utf-8 -*-
"""
17_make_trigger_midi.py
-----------------------
Write the second-pitch trigger files used by
01_perturbation_sensitivity.py and 02_sobol_variance.py with --note.

Each file is a copy of the standard trigger A_note_440Hz.mid in which ONLY
the note number of the note-on and note-off messages is changed. Everything
else is kept: type-1 file, 480 ticks per beat, default tempo, program 0,
velocity 64 on note-on and note-off, note-off 960 ticks (1.0 s) after the
note-on, end-of-track. The files are listed in conditioning.TRIGGER_FILES:

    note 45  A2, 110 Hz  ->  data/00_MIDI_FILES/A2_note_110Hz.mid
    note 81  A5, 880 Hz  ->  data/00_MIDI_FILES/A5_note_880Hz.mid

Checks (the script fails, and writes nothing more, on any problem):
  * the source file contains exactly one note-on and one note-off, both at
    the standard note 69;
  * every written file reads back, through both MIDI parsers of the
    pipeline (conditioning.load_midi_trigger and
    synths.base_synth.load_midi_events), as the requested note, 1.0 s,
    velocity 64;
  * apart from the note number, every message equals the source message.

An existing file is not overwritten unless --force is given (it is then
compared with what would be written, and reported as unchanged or changed).

Usage:
    python 17_make_trigger_midi.py              # writes notes 45 and 81
    python 17_make_trigger_midi.py --note 45
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mido

sys.path.insert(0, str(Path(__file__).parent))
import conditioning as C  # noqa: E402
import runlog  # noqa: E402
from synths.base_synth import load_midi_events  # noqa: E402


def _note_messages(mid: mido.MidiFile) -> list[mido.Message]:
    return [m for t in mid.tracks for m in t
            if m.type in ("note_on", "note_off")]


def build(source: mido.MidiFile, note: int) -> mido.MidiFile:
    """Copy of `source` with every note-on/off moved to `note`."""
    out = mido.MidiFile(type=source.type, ticks_per_beat=source.ticks_per_beat,
                        charset=source.charset)
    for track in source.tracks:
        new = mido.MidiTrack()
        for msg in track:
            new.append(msg.copy(note=note)
                       if msg.type in ("note_on", "note_off") else msg.copy())
        out.tracks.append(new)
    return out


def check_source(source: mido.MidiFile) -> None:
    notes = _note_messages(source)
    kinds = sorted(m.type for m in notes)
    if kinds != ["note_off", "note_on"] or any(m.note != C.MIDI_NOTE for m in notes):
        raise SystemExit(f"  ERROR: the source trigger must hold exactly one note-on and "
                         f"one note-off at note {C.MIDI_NOTE}; found {notes}")


def check_written(path: Path, note: int, source: mido.MidiFile) -> None:
    n1, dur1, vel1 = C.load_midi_trigger(str(path), expect_note=note)
    n2, dur2 = load_midi_events(str(path))
    problems = []
    if (n1, n2) != (note, note):
        problems.append(f"note read back as {n1} / {n2}")
    if abs(dur1 - C.NOTE_DURATION_SEC) > 1e-6 or abs(dur2 - C.NOTE_DURATION_SEC) > 1e-6:
        problems.append(f"duration read back as {dur1:.6f} / {dur2:.6f} s")
    if vel1 != C.VELOCITY:
        problems.append(f"velocity read back as {vel1}")
    back = mido.MidiFile(str(path))
    a = [m for t in source.tracks for m in t]
    b = [m for t in back.tracks for m in t]
    if len(a) != len(b):
        problems.append(f"{len(b)} messages instead of {len(a)}")
    else:
        for ma, mb in zip(a, b):
            expect = ma.copy(note=note) if ma.type in ("note_on", "note_off") else ma
            if expect != mb:
                problems.append(f"message differs: {mb} (expected {expect})")
    if back.ticks_per_beat != source.ticks_per_beat or back.type != source.type:
        problems.append("file type or resolution differs from the source")
    if problems:
        raise SystemExit(f"  ERROR in {path.name}: " + "; ".join(problems))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    others = sorted(n for n in C.TRIGGER_FILES if n != C.MIDI_NOTE)
    ap = argparse.ArgumentParser(description="Write the second-pitch trigger MIDI files.")
    ap.add_argument("--note", type=int, nargs="+", default=others, choices=others,
                    help=f"MIDI notes to write (default: {others})")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing files")
    args = ap.parse_args()

    log_path = runlog.start("17_make_trigger_midi", tag="n" + "_".join(map(str, args.note)))
    print(f"  Log file: {log_path}\n")

    source = mido.MidiFile(C.MIDI_FILE)
    check_source(source)
    print(f"  Source : {C.MIDI_FILE}")
    print(f"           {[str(m) for t in source.tracks for m in t]}")

    for note in args.note:
        path = Path(C.TRIGGER_FILES[note])
        new = build(source, note)
        if path.exists() and not args.force:
            print(f"  note {note}: {path.name} exists, kept (use --force to rewrite)")
            check_written(path, note, source)
            print(f"           read-back OK")
            continue
        old = path.read_bytes() if path.exists() else None
        new.save(str(path))
        state = ("written" if old is None
                 else "unchanged" if old == path.read_bytes() else "REWRITTEN (changed)")
        check_written(path, note, source)
        f0 = 440.0 * 2.0 ** ((note - 69) / 12.0)
        print(f"  note {note} ({f0:g} Hz): {path.name} {state}; read-back OK "
              f"(note {note}, {C.NOTE_DURATION_SEC:.1f} s, velocity {C.VELOCITY})")

    print("\n  Done.")


if __name__ == "__main__":
    main()
