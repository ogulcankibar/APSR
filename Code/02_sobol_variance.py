# -*- coding: utf-8 -*-
"""
02_sobol_variance.py
--------------------
Variance Test: Sobol-based output-variance validation V_i.

For each analysed parameter p_i:
  1. All other parameters anchored at the conditioned baseline
     (0.5; FluidSynth note.velocity and cc.volume pinned to 64/127 and
     excluded -> N=48 there).
  2. p_i takes K = 128 quasi-uniform values from the (unscrambled,
     deterministic) 1-D Sobol sequence in [0, 1] — the SAME K values for
     every parameter and backend, so V_i differences come purely from the
     output. (K is a power of two, at which Sobol sets are perfectly
     balanced.)
  3. Render K clips -> condition_clip (exact length + -23 LUFS).
  4. Every conditioned clip is EXPORTED as 16-bit WAV to the audio cache
     (every clip is kept).
  5. For each of the five feature maps (log-STFT [headline], log-mel, MFCC,
     RMS envelope, centroid track): stack the K maps, compute the variance
     of every cell across the K clips, and sum all cells -> raw V.
  6. Noise floor: the baseline is rendered twice; the per-cell variance
     between those two renders (summed) is subtracted from every raw V
     (clipped at zero) so render noise cannot masquerade as output variance
     on non-deterministic backends. No-op on deterministic backends.

The V_i ranking (CSV order, figure) uses the log-STFT variance; the other
four are transparency columns.

Output (every name carries a _K<K> suffix from --n-sobol, default _K128,
so runs with different K coexist without overwriting each other):
  results_v2/<synth>/sobol_variance_K<K>.csv
  results_v2/<synth>/sobol_variance_checkpoint_K<K>.csv      (for --resume)
  results_v2/<synth>/audio_cache_K<K>/p<idx>_<name>/sobol<k>_v<value>.wav
  ../figures/<synth>_sobol_variance_top15_K<K>.png

Usage:
    python 02_sobol_variance.py --synth torchsynth --device cuda
    python 02_sobol_variance.py --synth pedalboard
    python 02_sobol_variance.py --synth pyo --resume
    python 02_sobol_variance.py --synth fluidsynth --sf2 /path/to/sf_GMbank.sf2
    python 02_sobol_variance.py --synth torchsynth --no-export   # skip WAVs
    python 02_sobol_variance.py --synth torchsynth --n-sobol 64 --no-export
        # K=64 side run -> *_K64.* files next to the canonical *_K128.*
    python 02_sobol_variance.py --synth torchsynth --no-conditioning --no-export
        # ablation without loudness normalisation -> *_K128_nocond.*
    python 02_sobol_variance.py --synth fluidsynth --floor-pairs 3 --no-export
        # ablation with a pooled variance floor -> *_K128_fp3.*
    python 02_sobol_variance.py --synth fluidsynth --sf2 "..." --sf2-preset 48
        # second preset ('Strings') -> *_K128_pr048.* (+ audio_cache_K128_pr048)
    python 02_sobol_variance.py --synth csound --note 45 --n-sobol 32 --no-export
        # second pitch A2 (17_make_trigger_midi.py) -> *_K32_n45.*
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import os
import random
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import wavfile
from scipy.stats import qmc

ROOT = Path(__file__).parent            # Code/
sys.path.insert(0, str(ROOT))

import conditioning as C
import metrics as M
import runlog

# Reproducibility
torch.manual_seed(C.SEED)
np.random.seed(C.SEED)
random.seed(C.SEED)

# ── Constants ──────────────────────────────────────────────────────────────────
K_DEFAULT     = 128           # Sobol sample count (a power of two)
HEADLINE_MAP  = "log_stft"    # V_i ranking map

RESULTS_ROOT = ROOT / "results_v2"
FIG_DIR      = ROOT.parent / "figures"

SLOW_SYNTHS = {"pyo", "csound", "fluidsynth"}

_DISPLAY = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
    # FM and additive sources in the Pedalboard frame
    "pedalboard_fm":  "Pedalboard FM",
    "pedalboard_add": "Pedalboard additive",
}

_V_NAMES = M.VARIANCE_MAP_NAMES          # ["log_stft","log_mel","mfcc","rms_env","centroid"]

_CKPT_HEADER = (["param_idx", "param_name"]
                + [f"V_{v}" for v in _V_NAMES]
                + [f"rawV_{v}" for v in _V_NAMES])


def sobol_values(k: int) -> np.ndarray:
    """First k points of the deterministic (unscrambled) 1-D Sobol sequence."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # balance warning if k not a power of 2
        vals = qmc.Sobol(d=1, scramble=False).random(k)[:, 0]
    return vals.astype(np.float64)


# ── FluidSynth C-library log silencer (same as script 01) ──────────────────────

_LOG_SILENCED = False


def silence_fluidsynth_c_logging() -> bool:
    global _LOG_SILENCED
    import ctypes
    from ctypes.util import find_library
    dll = None
    for name in ("libfluidsynth-3", "fluidsynth-3", "libfluidsynth-2",
                 "fluidsynth-2", "libfluidsynth", "fluidsynth"):
        path = find_library(name)
        if path:
            try:
                dll = ctypes.CDLL(path)
                break
            except OSError:
                continue
    if dll is None or not hasattr(dll, "fluid_set_log_function"):
        return False
    dll.fluid_set_log_function.restype  = ctypes.c_void_p
    dll.fluid_set_log_function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    for level in (1, 2, 3, 4):
        dll.fluid_set_log_function(level, None, None)
    _LOG_SILENCED = True
    return True


_FD_SUPPRESS = False   # enabled ONLY for FluidSynth when log-silencing fails


@contextlib.contextmanager
def suppress_c_stderr():
    """fd-2 redirect fallback — FluidSynth only, and only when
    fluid_set_log_function is unavailable. MUST stay a no-op for every other
    backend: on Windows consoles, redirecting fd 2 around a Csound render
    invalidates the console stderr handle (WinError 6) once torch/matplotlib
    DLLs are loaded, silently killing the run."""
    if not _FD_SUPPRESS or _LOG_SILENCED:
        yield
        return
    sys.stderr.flush()
    saved_fd = os.dup(2)
    devnull  = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved_fd, 2)
        os.close(devnull)
        os.close(saved_fd)


# ── Synth factory (same as script 01) ──────────────────────────────────────────

def make_synth(synth_name: str, device: str, sf2: str | None = None,
               fs_offline: bool = False, fs_generators: bool = False,
               midi_file: str = C.MIDI_FILE,
               sf2_bank: int = 0, sf2_preset: int = 0):
    from synths import (TorchSynth, PyoSynth, FluidSynth, CsoundSynth, PedalboardSynth,
                        PedalboardFMSynth, PedalboardAdditiveSynth)
    kw = dict(midi_file=midi_file, sample_rate=C.SAMPLE_RATE,
              duration_sec=C.CLIP_SEC)
    if synth_name == "torchsynth":
        return TorchSynth(**kw, device=device)
    elif synth_name == "pyo":
        return PyoSynth(**kw)
    elif synth_name == "pedalboard":
        return PedalboardSynth(**kw)
    elif synth_name == "pedalboard_fm":
        return PedalboardFMSynth(**kw)
    elif synth_name == "pedalboard_add":
        return PedalboardAdditiveSynth(**kw)
    elif synth_name == "csound":
        return CsoundSynth(**kw)
    elif synth_name == "fluidsynth":
        if sf2:
            os.environ["FLUIDSYNTH_SF2"] = sf2
        kw.update(bank=sf2_bank, preset=sf2_preset)
        if fs_offline:
            return FluidSynth(**kw, start_audio_driver=False,
                              apply_generators=fs_generators)
        return FluidSynth(**kw)
    raise ValueError(f"Unknown synth '{synth_name}'.")


# ── Checkpoint helpers ─────────────────────────────────────────────────────────

def load_checkpoint(ckpt: Path) -> list[dict]:
    if not ckpt.exists():
        return []
    rows = []
    with open(ckpt, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r = {"param_idx": int(row["param_idx"]),
                 "param_name": row["param_name"]}
            for v in _V_NAMES:
                r[f"V_{v}"]    = float(row[f"V_{v}"])
                r[f"rawV_{v}"] = float(row[f"rawV_{v}"])
            rows.append(r)
    return rows


def append_checkpoint(row: dict, ckpt: Path) -> None:
    new = not ckpt.exists()
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with open(ckpt, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(_CKPT_HEADER)
        w.writerow([row["param_idx"], row["param_name"]]
                   + [f"{row[f'V_{v}']:.6g}" for v in _V_NAMES]
                   + [f"{row[f'rawV_{v}']:.6g}" for v in _V_NAMES])


def checkpoint_rows(ckpt: Path) -> int:
    if not ckpt.exists():
        return 0
    with open(ckpt, newline="", encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


# ── WAV export ─────────────────────────────────────────────────────────────────

def _safe_name(name: str) -> str:
    return re.sub(r"[^\w.\-]", "_", name)


def export_wav(clip: np.ndarray, path: Path) -> None:
    """Write a conditioned clip as 16-bit PCM WAV (clipped to [-1, 1])."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(clip, -1.0, 1.0)
    wavfile.write(str(path), C.SAMPLE_RATE, (data * 32767.0).astype(np.int16))


# ── Variance computation ───────────────────────────────────────────────────────

def summed_cell_variance(maps: list[dict[str, np.ndarray]]) -> dict[str, float]:
    """Per-cell variance across the K clips (ddof=1), summed over all cells,
    for each of the five feature maps."""
    out = {}
    for v in _V_NAMES:
        stack = np.stack([m[v] for m in maps])          # [K, ...]
        out[v] = float(stack.var(axis=0, ddof=1).sum())
    return out


def analyse_parameter(synth, baseline: np.ndarray, param_idx: int,
                      values: np.ndarray, floor: dict[str, float],
                      cache_dir: Path | None, normalise: bool = True) -> dict:
    """Render the K Sobol clips for one parameter, export WAVs, compute V."""
    K = len(values)
    batch = np.tile(baseline, (K, 1))
    batch[:, param_idx] = values.astype(np.float32)

    with suppress_c_stderr():
        audios = synth.render_batch(batch)              # [K, n_audio]

    name = synth.parameter_names[param_idx]
    maps = []
    for k in range(K):
        clip = C.condition_clip(np.asarray(audios[k]), normalise=normalise)
        maps.append(M.variance_maps(clip))
        if cache_dir is not None:
            export_wav(clip, cache_dir / f"p{param_idx:02d}_{_safe_name(name)}"
                             / f"sobol{k:02d}_v{values[k]:.4f}.wav")

    raw = summed_cell_variance(maps)

    out = {"param_idx": param_idx, "param_name": name}
    for v in _V_NAMES:
        out[f"rawV_{v}"] = raw[v]
        out[f"V_{v}"]    = max(raw[v] - floor[v], 0.0)
    return out


# ── Output ─────────────────────────────────────────────────────────────────────

def save_csv(synth_name: str, rows: list[dict], sfx: str = "") -> Path:
    out = RESULTS_ROOT / synth_name / f"sobol_variance{sfx}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (-r[f"V_{HEADLINE_MAP}"], r["param_name"]))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "param_name"]
                   + [f"V_{v}" for v in _V_NAMES]
                   + [f"rawV_{v}" for v in _V_NAMES])
        for rank, r in enumerate(rows, 1):
            w.writerow([rank, r["param_name"]]
                       + [f"{r[f'V_{v}']:.6g}" for v in _V_NAMES]
                       + [f"{r[f'rawV_{v}']:.6g}" for v in _V_NAMES])
    return out


def save_figure(synth_name: str, rows: list[dict], K: int, sfx: str = "") -> Path:
    import seaborn as sns
    from param_display import pretty_list

    top = sorted(rows, key=lambda r: -r[f"V_{HEADLINE_MAP}"])[:15]
    names  = pretty_list([r["param_name"] for r in top])
    values = [max(r[f"V_{HEADLINE_MAP}"], 1e-12) for r in top]

    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(top) + 1.6))
    sns.barplot(x=values, y=names, ax=ax, color="#6A1B9A", orient="h")
    ax.set_xscale("log")
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xlabel(f"Sobol Test output variance $V_i$ (log-STFT map, summed cell variance, "
                  f"$K{{=}}{K}$ Sobol values)")
    # No figure title: the LaTeX caption carries the backend name and the
    # noise-floor note.
    sns.despine(fig=fig)
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{synth_name}_sobol_variance_top15{sfx}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ── FluidSynth supervisor ──────────────────────────────────────────────────────

def supervise(args) -> int:
    ckpt = RESULTS_ROOT / args.synth / f"sobol_variance_checkpoint{args.out_suffix}.csv"
    resume, restarts, stalled = args.resume, 0, 0
    while True:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--synth", args.synth, "--n-sobol", str(args.n_sobol),
               "--device", args.device]
        if args.sf2:
            cmd += ["--sf2", args.sf2]
        if args.no_export:
            cmd += ["--no-export"]
        if args.no_conditioning:
            cmd += ["--no-conditioning"]
        cmd += ["--floor-pairs", str(args.floor_pairs)]
        cmd += ["--note", str(args.note)]
        cmd += ["--clip-sec", str(args.clip_sec)]
        cmd += ["--sf2-bank", str(args.sf2_bank), "--sf2-preset", str(args.sf2_preset)]
        if args.fs_offline:
            cmd += ["--fs-offline"]
        if args.fs_generators:
            cmd += ["--fs-generators"]
        if args.out_suffix:
            cmd += ["--out-suffix", args.out_suffix]
        if resume:
            cmd += ["--resume"]
        before = checkpoint_rows(ckpt)
        try:
            ret = subprocess.call(cmd)
        except KeyboardInterrupt:
            return 130
        if ret in (0, 130):
            return ret
        after   = checkpoint_rows(ckpt)
        resume  = True
        restarts += 1
        stalled = stalled + 1 if after <= before else 0
        if stalled >= 3:
            print("\n  [SUPERVISOR] No progress in 3 attempts — deterministic failure. Giving up.")
            return 1
        if restarts > args.max_restarts:
            print(f"\n  [SUPERVISOR] Reached --max-restarts={args.max_restarts}. Giving up.")
            return 1
        print(f"\n  [SUPERVISOR] Worker crashed (exit {ret}); {after} parameters "
              f"in checkpoint. Restarting (attempt {restarts})...\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Variance Test: Sobol output-variance validation V_i",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--synth", default="torchsynth", choices=sorted(_DISPLAY),
                   help="Synthesizer backend (default: torchsynth)")
    p.add_argument("--n-sobol", type=int, default=K_DEFAULT, metavar="K",
                   help=f"Sobol sample count per parameter (default {K_DEFAULT}; "
                        f"powers of two give balanced sets)")
    p.add_argument("--device", default="cpu",
                   help="Torch device for TorchSynth (default cpu)")
    p.add_argument("--sf2", default=None, metavar="PATH",
                   help="SoundFont path for FluidSynth (or FLUIDSYNTH_SF2 env var)")
    p.add_argument("--no-export", action="store_true",
                   help="Skip writing the WAV audio cache")
    p.add_argument("--resume", action="store_true",
                   help="Resume from results_v2/<synth>/sobol_variance_checkpoint_K<K>.csv")
    p.add_argument("--refinalize", action="store_true",
                   help="Recompute CSV + figure from the existing complete\n"
                        "checkpoint (no rendering). Use after figure changes\n"
                        "or accidental figure deletion.")
    p.add_argument("--no-conditioning", action="store_true",
                   help="Ablation: skip the -23 LUFS loudness stage\n"
                        "(exact-length guarantee kept). Auto-suffix _nocond.")
    p.add_argument("--floor-pairs", type=int, default=1, metavar="N",
                   help="Ablation: variance floor = per-map MAX over N\n"
                        "baseline render pairs (default 1). Auto-suffix _fpN.")
    p.add_argument("--out-suffix", default=None, metavar="SFX",
                   help="Suffix appended to all output names (CSV, checkpoint,\n"
                        "figure, audio_cache). Default: '_K<K>' from --n-sobol\n"
                        "plus any ablation tags, e.g. '_K128_fp3' — every\n"
                        "configuration gets its own file set.")
    p.add_argument("--max-restarts", type=int, default=25, metavar="N",
                   help="Max FluidSynth supervisor restarts (default 25)")
    p.add_argument("--fs-offline", action="store_true",
                   help="FluidSynth only: render offline through get_samples()\n"
                        "without starting the 'file' audio driver (the\n"
                        "driver caused the render noise).\n"
                        "Auto-suffix _offline (e.g. '_K128_offline').")
    p.add_argument("--fs-generators", action="store_true",
                   help="FluidSynth only, with --fs-offline: apply the 29 SF2\n"
                        "generator parameters as offsets on the preset.\n"
                        "Auto-suffix _gen\n"
                        "(e.g. '_K128_offline_gen').")
    p.add_argument("--note", type=int, default=C.MIDI_NOTE,
                   choices=sorted(C.TRIGGER_FILES), metavar="MIDI",
                   help=f"Trigger note (default {C.MIDI_NOTE} = A4). Second\n"
                        f"pitch: 45 (A2) or 81 (A5), same 1 s note and\n"
                        f"velocity 64 (files from 17_make_trigger_midi.py).\n"
                        f"Auto-suffix _n45 / _n81 (e.g. '_K32_n45').")
    p.add_argument("--sf2-bank", type=int, default=0, metavar="B",
                   help="FluidSynth only: SoundFont bank (default 0).\n"
                        "Auto-suffix _b<B> when not 0.")
    p.add_argument("--sf2-preset", type=int, default=0, metavar="P",
                   help="FluidSynth only: SoundFont program 0-127 (default 0 =\n"
                        "'Piano 1'). Second preset: 48\n"
                        "('Strings'). Auto-suffix _pr<PPP>, e.g. '_K128_pr048'.")
    p.add_argument("--clip-sec", type=float, default=C.CLIP_SEC, metavar="T",
                   help=f"Shorter tail: analyse only the first\n"
                        f"T seconds of every clip (default {C.CLIP_SEC:g} = the whole\n"
                        f"clip). Clips are still rendered for {C.CLIP_SEC:g} s, so every\n"
                        f"synth keeps its canonical note length; the cut comes\n"
                        f"before loudness normalisation. Auto-suffix _c<10*T>,\n"
                        f"e.g. _c15 for 1.5 s.")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if not args.refinalize:
        try:
            C.midi_file_for(args.note)
        except (ValueError, FileNotFoundError) as exc:
            p.error(str(exc))
    if args.fs_offline and args.synth != "fluidsynth":
        p.error("--fs-offline applies to --synth fluidsynth only")
    if args.fs_generators and not args.fs_offline:
        p.error("--fs-generators requires --fs-offline")
    if (args.sf2_bank or args.sf2_preset) and args.synth != "fluidsynth":
        p.error("--sf2-bank / --sf2-preset apply to --synth fluidsynth only")
    if not (0 <= args.sf2_preset <= 127):
        p.error("--sf2-preset must be in 0..127")
    if not (0 <= args.sf2_bank <= 128):
        p.error("--sf2-bank must be in 0..128")
    if not (0.1 <= args.clip_sec <= C.CLIP_SEC):
        p.error(f"--clip-sec must be in [0.1, {C.CLIP_SEC:g}]")
    if abs(args.clip_sec * 10 - round(args.clip_sec * 10)) > 1e-6:
        p.error("--clip-sec must be a multiple of 0.1 s")
    return args


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    if abs(args.clip_sec - C.CLIP_SEC) > 1e-9:
        # shorter analysis window (rendering unchanged)
        C.set_analysis_seconds(args.clip_sec)
    K    = args.n_sobol
    if args.floor_pairs < 1:
        print("  ERROR: --floor-pairs must be >= 1")
        sys.exit(2)
    if args.out_suffix is None:
        parts = [f"K{K}"]
        if args.no_conditioning:
            parts.append("nocond")
        if args.floor_pairs != 1:
            parts.append(f"fp{args.floor_pairs}")
        if args.fs_offline:
            parts.append("offline")
        if args.fs_generators:
            parts.append("gen")
        if args.note != C.MIDI_NOTE:
            parts.append(f"n{args.note}")
        if args.sf2_bank:
            parts.append(f"b{args.sf2_bank}")
        if args.sf2_preset:
            parts.append(f"pr{args.sf2_preset:03d}")
        if abs(args.clip_sec - C.CLIP_SEC) > 1e-9:
            parts.append(f"c{int(round(args.clip_sec * 10)):02d}")
        args.out_suffix = "_" + "_".join(parts)

    log_tag = args.synth + args.out_suffix + ("_worker" if args.worker else "")
    if args.refinalize:
        log_tag = args.synth + args.out_suffix + "_refinalize"
    log_path = runlog.start("02_sobol_variance", tag=log_tag)
    print(f"  Log file: {log_path}\n")

    sfx = args.out_suffix

    # ── Refinalize mode: rebuild outputs from an existing checkpoint ──────────
    if args.refinalize:
        ckpt = RESULTS_ROOT / args.synth / f"sobol_variance_checkpoint{sfx}.csv"
        if not ckpt.exists():
            print(f"  ERROR: no checkpoint at {ckpt}")
            sys.exit(1)
        # Not-analysed parameters (conditioning.NOT_CONNECTED)
        rows = C.drop_excluded(args.synth, load_checkpoint(ckpt))
        csv_path = save_csv(args.synth, rows, sfx)
        fig_path = save_figure(args.synth, rows, K, sfx)
        top = sorted(rows, key=lambda r: -r[f"V_{HEADLINE_MAP}"])[:5]
        print(f"  Refinalized {len(rows)} parameters (no rendering). Top-5 by V:")
        for rank, r in enumerate(top, 1):
            print(f"    {rank}. {r['param_name']:<28} V={r[f'V_{HEADLINE_MAP}']:.5g}")
        print(f"  CSV    ->  {csv_path}")
        print(f"  Figure ->  {fig_path}")
        return

    if args.synth == "fluidsynth" and not args.worker:
        sys.exit(supervise(args))

    ckpt = RESULTS_ROOT / args.synth / f"sobol_variance_checkpoint{sfx}.csv"
    if not args.resume and ckpt.exists():
        ckpt.unlink()
        print("  [INFO] Existing checkpoint deleted (fresh run; use --resume to keep it).")

    midi_file = C.midi_file_for(args.note)
    synth = make_synth(args.synth, args.device, args.sf2, fs_offline=args.fs_offline,
                       fs_generators=args.fs_generators, midi_file=midi_file,
                       sf2_bank=args.sf2_bank, sf2_preset=args.sf2_preset)
    if synth.midi_note != args.note:
        print(f"  ERROR: the synth parsed note {synth.midi_note} from {midi_file}, "
              f"expected {args.note}")
        sys.exit(1)
    trig_note, trig_dur, trig_vel = C.load_midi_trigger(midi_file, expect_note=args.note)
    if args.synth == "fluidsynth":
        print(f"  FluidSynth   : audio driver "
              f"{'started' if synth._start_driver else 'NOT started (offline rendering)'}"
              f"; SF2 generators {'APPLIED as offsets' if synth._apply_gens else 'not applied'}")
        quiet = silence_fluidsynth_c_logging()
        if not quiet:
            global _FD_SUPPRESS
            _FD_SUPPRESS = True
        print(f"  C-library log: {'silenced' if quiet else 'fd-redirect fallback'}")
        print(f"  SF2 preset   : bank {args.sf2_bank}, program {args.sf2_preset} "
              f"'{synth.preset_name()}'  ({Path(synth._sf2).name})")
        print(f"  FluidSynth   : {synth.describe()}")
    if args.synth == "torchsynth":
        print(f"  TorchSynth   : {synth.describe()}")

    baseline  = C.baseline_vector(synth)
    active    = C.active_parameter_indices(synth)
    names     = synth.parameter_names
    values    = sobol_values(K)
    cache_dir = None if args.no_export else RESULTS_ROOT / args.synth / f"audio_cache{sfx}"

    if K & (K - 1) != 0:
        print(f"  WARNING      : K={K} is not a power of two — Sobol set is "
              f"slightly unbalanced.")

    print("=" * 70)
    print("  Variance Test — Sobol Output-Variance Validation (V_i)")
    print(f"  Synth        : {_DISPLAY[args.synth]}  "
          f"({len(active)} analysed / {synth.n_parameters} total parameters)")
    normalise  = not args.no_conditioning
    cond_label = C.NORM_METHOD if normalise else "NO loudness conditioning (ablation)"
    print(f"  Trigger      : note {trig_note} "
          f"({440.0 * 2.0 ** ((trig_note - 69) / 12.0):g} Hz), {trig_dur:.1f}s, "
          f"velocity {trig_vel}  |  clip {C.CLIP_SEC}s @ {C.SAMPLE_RATE} Hz"
          f"  |  {Path(midi_file).name}")
    if C.ANALYSIS_SAMPLES != C.N_AUDIO:
        print(f"  Analysed     : first {C.ANALYSIS_SAMPLES / C.SAMPLE_RATE:g} s "
              f"({C.ANALYSIS_SAMPLES} samples) of each {C.CLIP_SEC:g} s render "
              f"(shorter tail; cut before loudness normalisation)")
    print(f"  Sobol K      : {K} deterministic quasi-uniform values "
          f"(same set for every parameter)")
    print(f"  Conditioning : {cond_label}")
    print(f"  V_i maps     : {', '.join(_V_NAMES)}  (headline: {HEADLINE_MAP})")
    print(f"  Audio cache  : {'DISABLED (--no-export)' if cache_dir is None else cache_dir}")
    if args.out_suffix != f"_K{K}":
        print(f"  Ablation     : outputs suffixed '{args.out_suffix}'")
    print("=" * 70)

    # Noise floor: per-cell variance between two renders of the baseline;
    # with --floor-pairs N the floor is the per-map MAX over N disjoint
    # baseline pairs (ablation — a single pair under-estimates
    # intermittent process-level noise). A discarded warm-up render precedes
    # the pairs (Pyo's first render per process is a one-off outlier).
    n_floor = 2 * args.floor_pairs
    print(f"  Rendering baseline (1 warm-up + {n_floor} for the variance floor)...")
    with suppress_c_stderr():
        _ = synth.render(baseline)               # warm-up, discarded
        pair_floors = []
        for _p in range(args.floor_pairs):
            base_a = C.condition_clip(np.asarray(synth.render(baseline)),
                                      normalise=normalise)
            base_b = C.condition_clip(np.asarray(synth.render(baseline)),
                                      normalise=normalise)
            pair_floors.append(summed_cell_variance(
                [M.variance_maps(base_a), M.variance_maps(base_b)]))
    floor = {v: max(p[v] for p in pair_floors) for v in _V_NAMES}
    print("  Var floor    : "
          + ", ".join(f"{v}={floor[v]:.3g}" for v in _V_NAMES))

    prior = C.drop_excluded(args.synth, load_checkpoint(ckpt)) if args.resume else []
    done  = {r["param_name"] for r in prior}
    rows  = list(prior)
    if done:
        print(f"  Resuming — {len(done)} parameters already in checkpoint.\n")

    if args.synth in SLOW_SYNTHS:
        print(f"  NOTE: {_DISPLAY[args.synth]} renders sequentially — "
              f"{len(active) * K} renders ahead.\n")

    t0 = time.time()
    n_done_session = 0
    for k_idx, i in enumerate(active):
        name = names[i]
        if name in done:
            print(f"  [{k_idx + 1:>3d}/{len(active)}]  {name:<32}  [checkpoint — skipped]")
            continue

        t_p = time.time()
        try:
            row = analyse_parameter(synth, baseline, i, values, floor, cache_dir,
                                    normalise=normalise)
        except KeyboardInterrupt:
            print(f"\n  Interrupted at '{name}'. {len(rows)} done; continue with --resume.")
            sys.exit(130)
        except Exception as exc:
            import traceback
            print(f"\n  STOPPED at parameter [{k_idx + 1}/{len(active)}] '{name}'.")
            print(f"  Error: {type(exc).__name__}: {exc}\n")
            traceback.print_exc(file=sys.stdout)
            print(f"\n  {len(rows)} completed parameters saved in {ckpt}")
            print("  Fix the problem, then continue with --resume.")
            sys.exit(1)

        rows.append(row)
        append_checkpoint(row, ckpt)
        n_done_session += 1
        remaining = sum(1 for j in active[k_idx + 1:] if names[j] not in done)
        eta = (time.time() - t0) / n_done_session * remaining
        print(f"  [{k_idx + 1:>3d}/{len(active)}]  {name:<32}  "
              f"V={row[f'V_{HEADLINE_MAP}']:>12.5g}  "
              f"{time.time() - t_p:5.1f}s  ETA {int(eta // 60)}m{int(eta % 60):02d}s")

    csv_path = save_csv(args.synth, rows, sfx)
    fig_path = save_figure(args.synth, rows, K, sfx)

    total = time.time() - t0
    top = sorted(rows, key=lambda r: -r[f"V_{HEADLINE_MAP}"])[:15]
    print(f"\n{'=' * 70}")
    print(f"  {_DISPLAY[args.synth]} — top-15 by V_i ({HEADLINE_MAP} map)")
    print(f"{'=' * 70}")
    print(f"  {'#':>3}  {'parameter':<28} "
          + "  ".join(f"{'V_' + v:>12}" for v in _V_NAMES))
    for rank, r in enumerate(top, 1):
        print(f"  {rank:>3}  {r['param_name']:<28} "
              + "  ".join(f"{r[f'V_{v}']:>12.5g}" for v in _V_NAMES))

    print(f"\n  Completed in {int(total // 60)}m{int(total % 60):02d}s"
          f"  ({len(rows)} parameters x {K} renders)")
    print(f"  CSV    ->  {csv_path}")
    print(f"  Figure ->  {fig_path}")
    if cache_dir is not None:
        print(f"  WAVs   ->  {cache_dir}")


if __name__ == "__main__":
    main()
