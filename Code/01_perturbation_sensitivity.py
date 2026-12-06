# -*- coding: utf-8 -*-
"""
01_perturbation_sensitivity.py
------------------------------
Sweep Test: local sweep sensitivity S_i.

For each analysed parameter p_i:
  1. All other parameters anchored at the conditioned baseline
     (0.5 everywhere; FluidSynth note.velocity and cc.volume pinned to
     64/127 and excluded -> N=48 there).
  2. p_i swept across G = 101 uniform steps in [0, 1] (0.00, 0.01, ..., 1.00).
  3. Every rendered clip conditioned (exact length + -23 LUFS EBU R128).
  4. REFERENCE = the sweep's own centre clip (p_i = 0.5). The 5-metric
     deviation of each of the other 100 clips is measured against it:
       RMS diff, log-STFT L2, log-mel L2, MFCC L2, spectral-centroid diff.
  5. S_i — MAGNITUDE definition (a within-sweep min-max would measure only
     the response shape and ignore magnitude):
       For each metric, the mean raw deviation over the 100 non-reference
       steps is min-max normalised ACROSS PARAMETERS (per backend), then
       S_i = mean of the five normalised per-metric values.
     Render-noise gate: the baseline is rendered twice; any metric whose
     sweep deviations never exceed 3x that render-to-render noise floor is
     zeroed before normalisation (no-op on deterministic backends).
     The legacy within-sweep shape score is kept as the S_shape column.

  --refinalize: recompute the final CSV + figure from an existing complete
  checkpoint without any rendering (e.g. after a change to the scoring or
  to a figure).

Output:
  results_v2/<synth>/perturbation_sensitivity.csv
      rank, param_name, S_i, per-metric normalised means, per-metric raw
      mean deviations, gated metrics
  results_v2/<synth>/perturbation_checkpoint.csv     (for --resume)
  ../figures/<synth>_perturbation_top15.png

FluidSynth: run normally — the script supervises itself in a worker
subprocess and auto-restarts from the checkpoint after the C library's
intermittent native crashes; its per-clip device errors are silenced via
fluid_set_log_function.

Ablations — each non-default flag
automatically suffixes every output (CSV, checkpoint, figure) so ablation
runs coexist with the canonical results:
    --no-conditioning   skip -23 LUFS normalisation (length kept)      -> _nocond
    --anchor A          background parameters + sweep reference at A     -> _aNN
    --n-sweep G         sweep-grid ablation                             -> _GNN
    --floor-pairs N     noise floor = per-metric MAX over N baseline
                        pairs instead of one                            -> _fpN
    --note 45 | 81      second pitch, A2 or A5 (same
                        1 s note, velocity 64; 17_make_trigger_midi.py) -> _n45 / _n81

Usage:
    python 01_perturbation_sensitivity.py --synth torchsynth --device cuda
    python 01_perturbation_sensitivity.py --synth pedalboard
    python 01_perturbation_sensitivity.py --synth pyo --resume
    python 01_perturbation_sensitivity.py --synth fluidsynth --sf2 /path/to/sf_GMbank.sf2
    python 01_perturbation_sensitivity.py --synth torchsynth --device cuda --no-conditioning
    python 01_perturbation_sensitivity.py --synth torchsynth --device cuda --anchor 0.25
    python 01_perturbation_sensitivity.py --synth fluidsynth --floor-pairs 3 --sf2 "..."
    python 01_perturbation_sensitivity.py --synth fluidsynth --sf2 "..." --sf2-preset 48
        # second preset ('Strings') -> *_pr048.*
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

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
G_DEFAULT   = 101          # 101 steps -> exact 0.01 grid incl. both endpoints
NOISE_GATE_K = 3.0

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

_CKPT_HEADER = (["param_idx", "param_name", "S_i", "ref_value"]
                + [f"nm_{m}" for m in M.METRIC_NAMES]
                + [f"raw_{m}" for m in M.METRIC_NAMES]
                + ["gated"])


# ── FluidSynth C-library log silencer ──────────────────────────────────────────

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
    for level in (1, 2, 3, 4):          # ERR, WARN, INFO, DBG (PANIC stays on)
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


# ── Synth factory ──────────────────────────────────────────────────────────────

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
                 "param_name": row["param_name"],
                 "S_i": float(row["S_i"]),
                 "ref_value": float(row["ref_value"]),
                 "gated": row["gated"]}
            for m in M.METRIC_NAMES:
                r[f"nm_{m}"]  = float(row[f"nm_{m}"])
                r[f"raw_{m}"] = float(row[f"raw_{m}"])
            rows.append(r)
    return rows


def append_checkpoint(row: dict, ckpt: Path) -> None:
    new = not ckpt.exists()
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with open(ckpt, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(_CKPT_HEADER)
        w.writerow([row["param_idx"], row["param_name"], f"{row['S_i']:.6f}",
                    f"{row['ref_value']:.4f}"]
                   + [f"{row[f'nm_{m}']:.6f}" for m in M.METRIC_NAMES]
                   + [f"{row[f'raw_{m}']:.6g}" for m in M.METRIC_NAMES]
                   + [row["gated"]])


def checkpoint_rows(ckpt: Path) -> int:
    if not ckpt.exists():
        return 0
    with open(ckpt, newline="", encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


# ── Core sweep ─────────────────────────────────────────────────────────────────

def sweep_parameter(synth, baseline: np.ndarray, param_idx: int,
                    sweep_vals: np.ndarray,
                    noise_floor: dict[str, float],
                    anchor: float = 0.5, normalise: bool = True) -> dict:
    """Render the G-step sweep for one parameter and compute S_i.

    Reference = the sweep's own clip at p_i = anchor (default 0.5; other
    anchors are the anchor ablation);
    deviations and S_i are computed over the remaining G-1 clips."""
    G = len(sweep_vals)
    batch = np.tile(baseline, (G, 1))
    batch[:, param_idx] = sweep_vals

    with suppress_c_stderr():
        audios = synth.render_batch(batch)          # [G, n_audio]

    feats = [M.features(C.condition_clip(np.asarray(audios[g]), normalise=normalise))
             for g in range(G)]

    ref_idx  = int(np.argmin(np.abs(np.asarray(sweep_vals, np.float64) - anchor)))
    feat_ref = feats[ref_idx]

    dev_rows = [M.deviations(feats[g], feat_ref)
                for g in range(G) if g != ref_idx]

    s_i, per_metric, gated = M.sensitivity_index(
        dev_rows, noise_floor=noise_floor, gate_k=NOISE_GATE_K)

    raw = np.array([[row[m] for m in M.METRIC_NAMES] for row in dev_rows])
    raw_means = raw.mean(axis=0)

    out = {"param_idx": param_idx,
           "param_name": synth.parameter_names[param_idx],
           "S_i": s_i,
           "ref_value": float(sweep_vals[ref_idx]),
           "gated": ";".join(gated)}
    for j, m in enumerate(M.METRIC_NAMES):
        out[f"nm_{m}"]  = per_metric[m]
        out[f"raw_{m}"] = float(raw_means[j])
    return out


# ── Finalisation: cross-parameter magnitude S_i ────────────────────────────────

def finalise_rows(rows: list[dict]) -> list[dict]:
    """Compute the magnitude S_i: per metric,
    gate-filtered raw mean deviations are min-max normalised ACROSS the
    parameters of this backend; S_i is the mean of the five normalised
    values. The within-sweep shape score from the checkpoint is preserved
    as S_shape."""
    raw = np.zeros((len(rows), len(M.METRIC_NAMES)))
    for i, r in enumerate(rows):
        gated = set(r["gated"].split(";")) if r["gated"] else set()
        for j, m in enumerate(M.METRIC_NAMES):
            raw[i, j] = 0.0 if m in gated else r[f"raw_{m}"]
    norm = M.minmax_columns(raw)

    out = []
    for i, r in enumerate(rows):
        rr = dict(r)
        rr["S_shape"] = r["S_i"]                  # legacy within-sweep score
        rr["S_i"]     = float(norm[i].mean())     # magnitude score
        for j, m in enumerate(M.METRIC_NAMES):
            rr[f"nm_{m}"] = float(norm[i, j])     # cross-parameter normalised
        out.append(rr)
    return out


# ── Output ─────────────────────────────────────────────────────────────────────

def save_csv(synth_name: str, rows: list[dict], sfx: str = "") -> Path:
    out = RESULTS_ROOT / synth_name / f"perturbation_sensitivity{sfx}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (-r["S_i"], r["param_name"]))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "param_name", "S_i", "S_shape", "ref_value"]
                   + [f"nm_{m}" for m in M.METRIC_NAMES]
                   + [f"raw_{m}" for m in M.METRIC_NAMES]
                   + ["gated"])
        for rank, r in enumerate(rows, 1):
            w.writerow([rank, r["param_name"], f"{r['S_i']:.6f}",
                        f"{r['S_shape']:.6f}", f"{r['ref_value']:.4f}"]
                       + [f"{r[f'nm_{m}']:.6f}" for m in M.METRIC_NAMES]
                       + [f"{r[f'raw_{m}']:.6g}" for m in M.METRIC_NAMES]
                       + [r["gated"]])
    return out


def save_figure(synth_name: str, rows: list[dict], sfx: str = "") -> Path:
    import seaborn as sns
    from param_display import pretty_list

    top = sorted(rows, key=lambda r: -r["S_i"])[:15]
    names  = pretty_list([r["param_name"] for r in top])
    values = [r["S_i"] for r in top]

    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(top) + 1.6))
    sns.barplot(x=values, y=names, ax=ax, color="#1565C0", orient="h")
    for i, v in enumerate(values):
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xlabel("Sweep Test score $S_i$  (magnitude, cross-parameter normalised, 5 metrics)")
    ax.set_xlim(0, 1.0)
    # No figure title: the LaTeX caption carries the backend, the grid size
    # and the conditioning note.
    sns.despine(fig=fig)
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{synth_name}_perturbation_top15{sfx}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ── FluidSynth supervisor (crash-resilient wrapper) ────────────────────────────

def supervise(args) -> int:
    ckpt = RESULTS_ROOT / args.synth / f"perturbation_checkpoint{args.out_suffix}.csv"
    resume, restarts, stalled = args.resume, 0, 0
    while True:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--synth", args.synth, "--n-sweep", str(args.n_sweep),
               "--device", args.device,
               "--anchor", str(args.anchor),
               "--floor-pairs", str(args.floor_pairs),
               "--note", str(args.note),
               "--clip-sec", str(args.clip_sec),
               "--sf2-bank", str(args.sf2_bank),
               "--sf2-preset", str(args.sf2_preset),
               "--out-suffix", args.out_suffix]
        if args.no_conditioning:
            cmd += ["--no-conditioning"]
        if args.sf2:
            cmd += ["--sf2", args.sf2]
        if args.fs_offline:
            cmd += ["--fs-offline"]
        if args.fs_generators:
            cmd += ["--fs-generators"]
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
        description="Sweep Test: perturbation sensitivity S_i",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--synth", default="torchsynth", choices=sorted(_DISPLAY),
                   help="Synthesizer backend (default: torchsynth)")
    p.add_argument("--n-sweep", type=int, default=G_DEFAULT, metavar="G",
                   help=f"Sweep steps per parameter (default {G_DEFAULT} -> exact 0.01 grid)")
    p.add_argument("--device", default="cpu",
                   help="Torch device for TorchSynth (default cpu)")
    p.add_argument("--sf2", default=None, metavar="PATH",
                   help="SoundFont path for FluidSynth (or FLUIDSYNTH_SF2 env var)")
    p.add_argument("--resume", action="store_true",
                   help="Resume from results_v2/<synth>/perturbation_checkpoint.csv")
    p.add_argument("--refinalize", action="store_true",
                   help="Recompute CSV + figure from the existing complete\n"
                        "checkpoint (no rendering). Use after the S_i\n"
                        "magnitude redefinition or figure changes.")
    p.add_argument("--no-conditioning", action="store_true",
                   help="Ablation: skip the -23 LUFS loudness stage\n"
                        "(exact-length guarantee kept). Auto-suffix _nocond.")
    p.add_argument("--anchor", type=float, default=0.5, metavar="A",
                   help="Ablation: background-parameter anchor and sweep\n"
                        "reference value (default 0.5). Auto-suffix _aNN.")
    p.add_argument("--floor-pairs", type=int, default=1, metavar="N",
                   help="Ablation: noise floor = per-metric MAX over N\n"
                        "baseline render pairs (default 1). Auto-suffix _fpN.")
    p.add_argument("--out-suffix", default=None, metavar="SFX",
                   help="Suffix for all outputs (CSV, checkpoint, figure).\n"
                        "Default: auto-composed from the ablation flags\n"
                        "(empty for a canonical run).")
    p.add_argument("--max-restarts", type=int, default=25, metavar="N",
                   help="Max FluidSynth supervisor restarts (default 25)")
    p.add_argument("--fs-offline", action="store_true",
                   help="FluidSynth only: render offline through get_samples()\n"
                        "without starting the 'file' audio driver (the\n"
                        "driver caused the render noise).\n"
                        "Auto-suffix _offline.")
    p.add_argument("--fs-generators", action="store_true",
                   help="FluidSynth only, with --fs-offline: apply the 29 SF2\n"
                        "generator parameters as offsets on the preset.\n"
                        "Auto-suffix _gen.")
    p.add_argument("--note", type=int, default=C.MIDI_NOTE,
                   choices=sorted(C.TRIGGER_FILES), metavar="MIDI",
                   help=f"Trigger note (default {C.MIDI_NOTE} = A4). Second\n"
                        f"pitch: 45 (A2) or 81 (A5), same 1 s note and\n"
                        f"velocity 64 (files from 17_make_trigger_midi.py).\n"
                        f"Auto-suffix _n45 / _n81.")
    p.add_argument("--sf2-bank", type=int, default=0, metavar="B",
                   help="FluidSynth only: SoundFont bank (default 0).\n"
                        "Auto-suffix _b<B> when not 0.")
    p.add_argument("--sf2-preset", type=int, default=0, metavar="P",
                   help="FluidSynth only: SoundFont program 0-127 (default 0 =\n"
                        "'Piano 1'). Second preset: 48\n"
                        "('Strings'). Auto-suffix _pr<PPP>, e.g. _pr048.")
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
    if not (0.0 <= args.anchor <= 1.0):
        p.error("--anchor must be in [0, 1]")
    if args.floor_pairs < 1:
        p.error("--floor-pairs must be >= 1")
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
    if args.out_suffix is None:
        parts = []
        if args.fs_offline:
            parts.append("offline")
        if args.fs_generators:
            parts.append("gen")
        if args.no_conditioning:
            parts.append("nocond")
        if abs(args.anchor - 0.5) > 1e-9:
            parts.append(f"a{int(round(args.anchor * 100)):02d}")
        if args.n_sweep != G_DEFAULT:
            parts.append(f"G{args.n_sweep}")
        if args.floor_pairs != 1:
            parts.append(f"fp{args.floor_pairs}")
        if args.note != C.MIDI_NOTE:
            parts.append(f"n{args.note}")
        if args.sf2_bank:
            parts.append(f"b{args.sf2_bank}")
        if args.sf2_preset:
            parts.append(f"pr{args.sf2_preset:03d}")
        if abs(args.clip_sec - C.CLIP_SEC) > 1e-9:
            parts.append(f"c{int(round(args.clip_sec * 10)):02d}")
        args.out_suffix = ("_" + "_".join(parts)) if parts else ""
    return args


def print_top15(synth_name: str, rows: list[dict]) -> None:
    top = sorted(rows, key=lambda r: -r["S_i"])[:15]
    print(f"\n{'=' * 70}")
    print(f"  {_DISPLAY[synth_name]} — top-15 by S_i (magnitude)")
    print(f"{'=' * 70}")
    print(f"  {'#':>3}  {'parameter':<28} {'S_i':>7} {'S_shape':>8}  "
          + "  ".join(f"{'nm_' + m:>9}" for m in M.METRIC_NAMES))
    for rank, r in enumerate(top, 1):
        print(f"  {rank:>3}  {r['param_name']:<28} {r['S_i']:>7.4f} "
              f"{r['S_shape']:>8.4f}  "
              + "  ".join(f"{r[f'nm_{m}']:>9.4f}" for m in M.METRIC_NAMES))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    if abs(args.clip_sec - C.CLIP_SEC) > 1e-9:
        # shorter analysis window (rendering unchanged)
        C.set_analysis_seconds(args.clip_sec)
    G    = args.n_sweep
    sfx  = args.out_suffix
    normalise  = not args.no_conditioning
    cond_label = C.NORM_METHOD if normalise else "NO loudness conditioning (ablation)"

    log_tag = args.synth + sfx + ("_worker" if args.worker else "")
    if args.refinalize:
        log_tag = args.synth + sfx + "_refinalize"
    log_path = runlog.start("01_perturbation_sensitivity", tag=log_tag)
    print(f"  Log file: {log_path}\n")

    # ── Refinalize mode: recompute outputs from an existing checkpoint ────────
    if args.refinalize:
        ckpt = RESULTS_ROOT / args.synth / f"perturbation_checkpoint{sfx}.csv"
        if not ckpt.exists():
            print(f"  ERROR: no checkpoint at {ckpt}")
            sys.exit(1)
        # Not-analysed parameters (conditioning.NOT_CONNECTED)
        # are dropped BEFORE the cross-parameter min-max normalisation.
        rows = finalise_rows(C.drop_excluded(args.synth, load_checkpoint(ckpt)))
        csv_path = save_csv(args.synth, rows, sfx)
        fig_path = save_figure(args.synth, rows, sfx)
        print_top15(args.synth, rows)
        print(f"\n  Refinalized {len(rows)} parameters (no rendering).")
        print(f"  CSV    ->  {csv_path}")
        print(f"  Figure ->  {fig_path}")
        return

    # FluidSynth runs under the crash supervisor (supervisor and each worker
    # subprocess write separate log files)
    if args.synth == "fluidsynth" and not args.worker:
        sys.exit(supervise(args))

    ckpt = RESULTS_ROOT / args.synth / f"perturbation_checkpoint{sfx}.csv"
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
    if args.synth == "fluidsynth":
        print(f"  FluidSynth   : audio driver "
              f"{'started' if synth._start_driver else 'NOT started (offline rendering)'}"
              f"; SF2 generators {'APPLIED as offsets' if synth._apply_gens else 'not applied'}")
        quiet = silence_fluidsynth_c_logging()
        if not quiet:
            global _FD_SUPPRESS
            _FD_SUPPRESS = True
        print(f"  SF2 preset   : bank {args.sf2_bank}, program {args.sf2_preset} "
              f"'{synth.preset_name()}'  ({Path(synth._sf2).name})")
        print(f"  FluidSynth   : {synth.describe()}")
    else:
        quiet = None
    if args.synth == "torchsynth":
        print(f"  TorchSynth   : {synth.describe()}")

    baseline = C.baseline_vector(synth, args.anchor)
    active   = C.active_parameter_indices(synth)
    names    = synth.parameter_names

    trig_note, trig_dur, trig_vel = C.load_midi_trigger(midi_file, expect_note=args.note)

    print("=" * 70)
    print("  Sweep Test — Perturbation Sensitivity  (S_i)")
    print(f"  Synth        : {_DISPLAY[args.synth]}  "
          f"({len(active)} analysed / {synth.n_parameters} total parameters)")
    print(f"  Trigger      : note {trig_note} "
          f"({440.0 * 2.0 ** ((trig_note - 69) / 12.0):g} Hz), {trig_dur:.1f}s, "
          f"velocity {trig_vel}  |  clip {C.CLIP_SEC}s @ {C.SAMPLE_RATE} Hz"
          f"  |  {Path(midi_file).name}")
    if C.ANALYSIS_SAMPLES != C.N_AUDIO:
        print(f"  Analysed     : first {C.ANALYSIS_SAMPLES / C.SAMPLE_RATE:g} s "
              f"({C.ANALYSIS_SAMPLES} samples) of each {C.CLIP_SEC:g} s render "
              f"(shorter tail; cut before loudness normalisation)")
    print(f"  Sweep G      : {G}  (step = {1.0 / (G - 1):.4f})")
    print(f"  Reference    : in-sweep clip at p_i = {args.anchor:g} "
          f"(background anchor {args.anchor:g})")
    if float(np.abs(np.linspace(0.0, 1.0, G) - args.anchor).min()) > 1e-9:
        print(f"  WARNING      : G={G} has no exact {args.anchor:g} grid point — "
              f"the closest step is used as reference.")
    print(f"  Conditioning : {cond_label}")
    print(f"  Metrics      : {', '.join(M.METRIC_NAMES)}  "
          f"(noise gate: {NOISE_GATE_K}x render-to-render floor, "
          f"{args.floor_pairs} pair(s))")
    if sfx:
        print(f"  Ablation     : outputs suffixed '{sfx}'")
    if quiet is not None:
        print(f"  C-library log: {'silenced' if quiet else 'fd-redirect fallback'}")
    print("=" * 70)

    # Render-to-render noise floor; with --floor-pairs N the floor is the
    # per-metric MAX over N disjoint baseline pairs (ablation —
    # a single pair under-estimates intermittent process-level noise).
    # A discarded warm-up render precedes the pairs: some engines (Pyo)
    # produce a one-off different first render per process, which would
    # otherwise inflate the floor and over-gate.
    n_floor = 2 * args.floor_pairs
    print(f"  Rendering baseline (1 warm-up + {n_floor} for the noise floor)...")
    with suppress_c_stderr():
        _ = synth.render(baseline)               # warm-up, discarded
        pair_floors = []
        for _p in range(args.floor_pairs):
            base_a = C.condition_clip(np.asarray(synth.render(baseline)),
                                      normalise=normalise)
            base_b = C.condition_clip(np.asarray(synth.render(baseline)),
                                      normalise=normalise)
            pair_floors.append(M.deviations(M.features(base_b), M.features(base_a)))
    noise_floor = {m: max(p[m] for p in pair_floors) for m in M.METRIC_NAMES}
    print("  Noise floor  : "
          + ", ".join(f"{m}={noise_floor[m]:.3g}" for m in M.METRIC_NAMES))

    prior = C.drop_excluded(args.synth, load_checkpoint(ckpt)) if args.resume else []
    done  = {r["param_name"] for r in prior}
    rows  = list(prior)
    if done:
        print(f"  Resuming — {len(done)} parameters already in checkpoint.\n")

    if args.synth in SLOW_SYNTHS:
        print(f"  NOTE: {_DISPLAY[args.synth]} renders sequentially — "
              f"{len(active) * G} renders ahead; expect a long run.\n")

    t0 = time.time()
    n_done_session = 0
    sweep_vals = None
    for k, i in enumerate(active):
        name = names[i]
        if name in done:
            print(f"  [{k + 1:>3d}/{len(active)}]  {name:<32}  [checkpoint — skipped]")
            continue

        p_min, p_max = synth.parameter_ranges[i]
        sweep_vals = np.linspace(p_min, p_max, G, dtype=np.float32)
        t_p = time.time()
        try:
            row = sweep_parameter(synth, baseline, i, sweep_vals, noise_floor,
                                  anchor=args.anchor, normalise=normalise)
        except KeyboardInterrupt:
            print(f"\n  Interrupted at '{name}'. {len(rows)} done; continue with --resume.")
            sys.exit(130)
        except Exception as exc:
            import traceback
            print(f"\n  STOPPED at parameter [{k + 1}/{len(active)}] '{name}'.")
            print(f"  Error: {type(exc).__name__}: {exc}\n")
            traceback.print_exc(file=sys.stdout)
            print(f"\n  {len(rows)} completed parameters saved in {ckpt}")
            print("  Fix the problem, then continue with --resume.")
            sys.exit(1)

        rows.append(row)
        append_checkpoint(row, ckpt)
        n_done_session += 1
        remaining = sum(1 for j in active[k + 1:] if names[j] not in done)
        eta = (time.time() - t0) / n_done_session * remaining
        gate_tag = f"  gated:{row['gated']}" if row["gated"] else ""
        print(f"  [{k + 1:>3d}/{len(active)}]  {name:<32}  "
              f"rawSTFT={row['raw_log_stft']:>9.4g}  "
              f"{time.time() - t_p:5.1f}s  ETA {int(eta // 60)}m{int(eta % 60):02d}s{gate_tag}")

    rows = finalise_rows(rows)
    csv_path = save_csv(args.synth, rows, sfx)
    fig_path = save_figure(args.synth, rows, sfx)

    total = time.time() - t0
    print_top15(args.synth, rows)

    print(f"\n  Completed in {int(total // 60)}m{int(total % 60):02d}s"
          f"  ({len(rows)} parameters x {G} renders)")
    print(f"  CSV    ->  {csv_path}")
    print(f"  Figure ->  {fig_path}")


if __name__ == "__main__":
    main()
