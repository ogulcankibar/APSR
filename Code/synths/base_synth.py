# -*- coding: utf-8 -*-
"""
synths/base_synth.py
---------------------
Abstract base class for all synthesizers in the sensitivity analysis pipeline.

Each child class must implement:
    - render(parameters)  → mono float32 np.ndarray [n_audio]
    - n_parameters        → int
    - parameter_names     → list[str]

The `load_midi_events` helper parses the MIDI file and returns the first
note-on event as (midi_note: int, duration_seconds: float).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import mido
import numpy as np


class Synth(ABC):
    """Abstract base class for all synthesizers."""

    def __init__(self, midi_file: str, sample_rate: int = 48000,
                 duration_sec: float = 3.0) -> None:
        self.midi_file   = midi_file
        self.sample_rate = sample_rate
        self.duration_sec = duration_sec
        self.midi_note, self.midi_duration = load_midi_events(midi_file)

    # ── Abstract interface ────────────────────────────────────────────────────

    @abstractmethod
    def render(self, parameters: np.ndarray) -> np.ndarray:
        """Render one audio waveform for the given parameter vector.

        Args:
            parameters: float32 array of shape [n_parameters], values in [0, 1].

        Returns:
            Mono audio waveform, float32, shape [n_audio], values in [-1, 1].
        """

    @property
    @abstractmethod
    def n_parameters(self) -> int:
        """Number of synthesis parameters this synth exposes."""

    @property
    @abstractmethod
    def parameter_names(self) -> list[str]:
        """Human-readable name for each parameter (length == n_parameters)."""

    # ── Concrete helpers ──────────────────────────────────────────────────────

    @property
    def parameter_ranges(self) -> list[tuple[float, float]]:
        """(min, max) sweep range for each parameter.

        Override in subclasses for parameters with non-[0,1] ranges.
        Default: all parameters sweep the full [0.0, 1.0] range.
        Step size per parameter: (max - min) / G
        """
        return [(0.0, 1.0)] * self.n_parameters

    @property
    def n_audio(self) -> int:
        return int(self.sample_rate * self.duration_sec)

    def validate_parameters(self, parameters: np.ndarray) -> None:
        if len(parameters) != self.n_parameters:
            raise ValueError(
                f"{type(self).__name__} expects {self.n_parameters} parameters, "
                f"got {len(parameters)}."
            )

    def render_batch(self, param_matrix: np.ndarray) -> np.ndarray:
        """Render multiple parameter vectors one at a time.

        Args:
            param_matrix: float32 array [N, n_parameters].

        Returns:
            float32 array [N, n_audio].
        """
        return np.stack([self.render(p) for p in param_matrix])

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"n_parameters={self.n_parameters}, "
            f"sr={self.sample_rate}, "
            f"midi_note={self.midi_note}, "
            f"duration={self.midi_duration:.2f}s)"
        )


# ── Module-level MIDI helper ──────────────────────────────────────────────────

def load_midi_events(midi_file: str) -> tuple[int, float]:
    """Parse a MIDI file and return the first note-on event.

    Args:
        midi_file: Path to a .mid file.

    Returns:
        (midi_note, duration_seconds) — first note's pitch and length.
        Falls back to (A4=69, 1.0 s) if no note-on/off pair is found.
    """
    mid    = mido.MidiFile(midi_file)
    tpb    = mid.ticks_per_beat

    note_on_tick: dict[int, int]  = {}
    note_on_tempo: dict[int, int] = {}
    current_tempo = 500_000  # 120 BPM default

    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                current_tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                note_on_tick[msg.note]  = abs_tick
                note_on_tempo[msg.note] = current_tempo
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                # note_off events may carry a non-zero release velocity
                # (e.g. A_note_440Hz.mid has note_off velocity=64); requiring
                # velocity == 0 silently skipped them and fell through to the
                # (69, 1.0) fallback below.
                if msg.note in note_on_tick:
                    duration_ticks = abs_tick - note_on_tick[msg.note]
                    tempo          = note_on_tempo[msg.note]
                    duration_sec   = mido.tick2second(duration_ticks, tpb, tempo)
                    return msg.note, duration_sec

    return 69, 1.0
