# -*- coding: utf-8 -*-
"""
04_sweep_spectrograms.py
------------------------
Visual check. For each synthesizer, take the rank-1 parameter from the
pipeline (Sweep Test S_i by default, or Variance Test V_i with --rank-by v)
and render audio at 5 uniformly spaced values: [0.0, 0.25, 0.5, 0.75, 1.0].
All other parameters are held at the conditioned baseline (0.5; FluidSynth
note.velocity and cc.volume pinned to 64/127). Every clip is conditioned (exact length +
-23 LUFS EBU R128) before the spectrogram, so the images show exactly what
the analysis sees — gain is decoupled, spectral/temporal structure remains.

Outputs:
  figures/<synth>_sweep_spectrograms.png  — 1-row × 5-col per synth; the
        paper's spectrogram strips (main Fig. TorchSynth, supplementary
        Figs. S4–S7). Drawn at the final JAES print width of 170 mm with
        every text >= 8 pt, a frequency scale in kHz, a time scale in s and a
        colour bar in dB, and audited on save.
  figures/all_sweep_spectrograms.png      — 5-row × 5-col combined (not used
        in either document; free-size layout)

--from-cache builds the strips from the conditioned WAVs that
10_export_sweep_audio.py already wrote (--steps 5 gives exactly the five
values shown here) instead of rendering, so the figures can be regenerated
without loading any synthesizer. Those WAVs are 16-bit and clipped to
[-1, 1]; at the 43 dB display range of the strips this is invisible.

Usage:
    python 04_sweep_spectrograms.py --synth torchsynth
    python 04_sweep_spectrograms.py --synth fluidsynth --sf2 /path/to/soundfont.sf2
    python 04_sweep_spectrograms.py --all [--sf2 <path>]
    python 04_sweep_spectrograms.py --all --rank-by v   # use V_i rank-1
    python 04_sweep_spectrograms.py --all --from-cache  # no rendering
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from scipy.io import wavfile

ROOT      = Path(__file__).parent
PROJ_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import conditioning as C
import figure_style as FS
import runlog
from param_display import pretty

# Reproducibility
np.random.seed(C.SEED)
random.seed(C.SEED)
torch.manual_seed(C.SEED)

# ── Paths / constants (from conditioning) ──────────────────────────────────────
MIDI_FILE    = C.MIDI_FILE
SAMPLE_RATE  = C.SAMPLE_RATE
DURATION_SEC = C.CLIP_SEC
RESULTS_ROOT = ROOT / "results_v2"
SWEEP_VALS   = [0.0, 0.25, 0.5, 0.75, 1.0]   # 5 sweep points per parameter

# Which ranked CSV + score column each --rank-by mode reads
# (Sobol outputs are K-suffixed; the canonical run is K=128)
_RANK_SOURCES = {
    "s": ("perturbation_sensitivity.csv", "S_i",        "S_i"),
    "v": ("sobol_variance_K128.csv",      "V_log_stft", "V_i"),
}

_DISPLAY_NAME = {
    "torchsynth": "TorchSynth",
    "pyo":        "Pyo",
    "pedalboard": "Pedalboard",
    "csound":     "Csound",
    "fluidsynth": "FluidSynth",
}

ALL_SYNTHS = ["torchsynth", "pyo", "pedalboard", "csound", "fluidsynth"]

# Log-mel settings of log_mel_spectrogram() below; the strip's frequency axis
# is labelled from the same mel mapping.
N_MELS     = 80
FREQ_TICKS = [200.0, 1000.0, 5000.0, 20000.0]          # Hz, ~evenly spaced in mel
NATS_TO_DB = 10.0 / np.log(10.0)                        # ln(power) -> dB


# ── Log-mel spectrogram (no librosa) ──────────────────────────────────────────

def log_mel_spectrogram(audio: np.ndarray, sr: int,
                        n_mels: int = 80, n_fft: int = 2048,
                        hop: int = 512, peak: float | None = None) -> np.ndarray:
    """Return log-mel spectrogram [n_mels, T].

    peak: amplitude-normalisation reference. Pass the SHARED maximum absolute
    sample value across all clips of one figure so that loudness differences
    between sweep values stay visible (a silent clip stays dark instead of
    having its noise floor blown up to full scale). None = per-clip peak
    (legacy behaviour)."""
    audio = audio.astype(np.float64)
    if peak is None:
        peak = float(np.max(np.abs(audio)))
    audio = audio / (peak + 1e-9)

    win = np.hanning(n_fft)
    if len(audio) < n_fft:
        audio = np.pad(audio, (0, n_fft - len(audio)))

    n_frames = 1 + (len(audio) - n_fft) // hop
    spec = np.zeros((n_fft // 2 + 1, n_frames), dtype=np.float64)
    for t in range(n_frames):
        frame = audio[t * hop: t * hop + n_fft] * win
        spec[:, t] = np.abs(np.fft.rfft(frame)) ** 2

    mel_min = 0.0
    mel_max = 2595.0 * np.log10(1.0 + (sr / 2) / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts  = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins    = np.clip(
        np.floor(hz_pts * (n_fft + 1) / sr).astype(int), 0, n_fft // 2
    )

    fbank = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        fl, fc, fr = bins[m - 1], bins[m], bins[m + 1]
        if fc > fl:
            for k in range(fl, fc):
                fbank[m - 1, k] = (k - fl) / (fc - fl)
        if fr > fc:
            for k in range(fc, fr):
                fbank[m - 1, k] = (fr - k) / (fr - fc)

    return np.log(np.dot(fbank, spec) + 1e-9)


# ── CSV helpers ────────────────────────────────────────────────────────────────

def load_rank1(synth_name: str, rank_by: str) -> dict:
    """Return the rank-1 parameter dict from the chosen new-pipeline CSV.

    rank_by: 's' -> Sweep Test perturbation_sensitivity.csv (score S_i)
             'v' -> Sobol Test sobol_variance_K128.csv      (score V_log_stft)"""
    fname, col, label = _RANK_SOURCES[rank_by]
    csv_path = RESULTS_ROOT / synth_name / fname
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            f"Run 0{'1_perturbation_sensitivity' if rank_by == 's' else '2_sobol_variance'}.py first.")
    best = None
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            score = float(row[col])
            if best is None or score > best["score"]:
                best = {"rank": int(row["rank"]),
                        "param_name": row["param_name"],
                        "score": score,
                        "score_label": label}
    if best is None:
        raise ValueError(f"No rows in {csv_path}")
    # Readable label for figure text; param_name stays raw for index lookup.
    best["param_label"] = pretty(best["param_name"])
    return best


# ── Synth factory ──────────────────────────────────────────────────────────────

def make_synth(synth_name: str, sf2: str | None = None, device: str = "cpu"):
    from synths import TorchSynth, PyoSynth, FluidSynth, CsoundSynth, PedalboardSynth
    kw = dict(midi_file=MIDI_FILE, sample_rate=SAMPLE_RATE, duration_sec=DURATION_SEC)
    if synth_name == "torchsynth":
        return TorchSynth(**kw, device=device)
    elif synth_name == "pyo":
        return PyoSynth(**kw)
    elif synth_name == "pedalboard":
        return PedalboardSynth(**kw)
    elif synth_name == "csound":
        return CsoundSynth(**kw)
    elif synth_name == "fluidsynth":
        if sf2:
            os.environ["FLUIDSYNTH_SF2"] = sf2
        return FluidSynth(**kw)
    raise ValueError(f"Unknown synth '{synth_name}'.")


def find_param_idx(synth, name: str) -> int:
    names = synth.parameter_names
    if name in names:
        return names.index(name)
    matches = [i for i, n in enumerate(names) if name in n or n in name]
    if matches:
        return matches[0]
    raise ValueError(f"Parameter '{name}' not found in {type(synth).__name__}.parameter_names")


# ── Render 5-point sweep ───────────────────────────────────────────────────────

def render_sweep(synth, param_idx: int,
                 sweep_vals: list[float] = SWEEP_VALS) -> np.ndarray:
    """
    Render one audio clip per sweep value, then condition each clip
    (exact length + -23 LUFS) so the spectrograms match the analysis.
    Returns [len(sweep_vals), N_AUDIO]. Other parameters held at the
    conditioned baseline (0.5; FluidSynth velocity pinned).
    """
    G        = len(sweep_vals)
    baseline = C.baseline_vector(synth)
    _ = synth.render(baseline)             # warm-up, discarded (Pyo's first
                                           # render per process is an outlier)
    batch    = np.tile(baseline, (G, 1))
    for j, v in enumerate(sweep_vals):
        batch[j, param_idx] = float(v)
    raw = synth.render_batch(batch)        # [G, n_audio]
    return np.stack([C.condition_clip(np.asarray(raw[j])) for j in range(G)])


# ── Shared spectrogram + colour scale ──────────────────────────────────────────

def _shared_specs(audios: np.ndarray, n_vals: int):
    """Log-mel spectrograms of the n_vals clips with ONE shared amplitude
    reference and ONE shared (vmin, vmax), so the panels stay comparable
    (a silent p=0 clip stays dark instead of blowing up to full scale)."""
    peak  = max(float(np.max(np.abs(audios[j].astype(np.float64))))
                for j in range(n_vals))
    specs = [log_mel_spectrogram(audios[j], SAMPLE_RATE, peak=peak)
             for j in range(n_vals)]
    vmax  = max(s.max() for s in specs)
    vmin  = max(min(s.min() for s in specs), vmax - 10.0)   # clamp for contrast
    return specs, vmin, vmax


# ── Per-value split figures (one PNG per sweep value) ──────────────────────────

def save_split_figures(synth_name: str, audios: np.ndarray,
                       pinfo: dict, out_dir: Path) -> list[Path]:
    """Save each of the 5 sweep-value spectrograms as its own PNG.
    Shared vmin/vmax across the 5 so the separate files remain comparable."""
    display = _DISPLAY_NAME[synth_name]
    specs, vmin, vmax = _shared_specs(audios, len(SWEEP_VALS))
    paths = []
    for spec, val in zip(specs, SWEEP_VALS):
        fig, ax = plt.subplots(figsize=(4.4, 3.0))
        im = ax.imshow(spec, aspect="auto", origin="lower",
                       vmin=vmin, vmax=vmax, cmap="magma")
        T = spec.shape[1]
        ax.set_xticks(np.linspace(0, T - 1, 4))
        ax.set_xticklabels([f"{t:.1f}s" for t in np.linspace(0, DURATION_SEC, 4)],
                           fontsize=7)
        ax.set_yticks([])
        ax.set_xlabel("Time", fontsize=8)
        ax.set_title(f"{display} — {pinfo['param_label']}   $p = {val:.2f}$\n"
                     f"{pinfo['score_label']} = {pinfo['score']:.3g}  "
                     f"(conditioned, -23 LUFS)", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label="Log-Mel", format="%.0f")
        plt.tight_layout()
        tag = f"{val:.2f}".replace(".", "")            # 0.00 -> 000, 0.25 -> 025
        out = out_dir / f"{synth_name}_spec_p{tag}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(out)
    print(f"  Split: saved {len(paths)} individual spectrograms "
          f"({synth_name}_spec_p000..p100.png)")
    return paths


# ── Per-synth 1×5 figure ──────────────────────────────────────────────────────

def _mel_row(freq_hz: float, sr: int = SAMPLE_RATE, n_mels: int = N_MELS) -> float:
    """Fractional row index of log_mel_spectrogram() at which a frequency
    sits (row m holds the band centred on mel point m + 1)."""
    mel_max = 2595.0 * np.log10(1.0 + (sr / 2) / 700.0)
    mel     = 2595.0 * np.log10(1.0 + freq_hz / 700.0)
    return mel / mel_max * (n_mels + 1) - 1.0


def plot_sweep_row(axes: np.ndarray, audios: np.ndarray,
                   sweep_vals: list[float]):
    """
    Fill a 1-D array of 5 axes with spectrograms on one shared colour scale.

    axes      : shape [5]
    audios    : shape [5, n_audio]
    Returns the last image, for the shared colour bar.

    Values are shown in dB relative to the strip's maximum (a 10-neper range
    is 43.4 dB), so that the scale carries a unit as JAES requires for
    figures presenting data.
    """
    specs, vmin, vmax = _shared_specs(audios, len(sweep_vals))
    db_floor = (vmin - vmax) * NATS_TO_DB                   # about -43.4 dB
    y_ticks  = [_mel_row(f) for f in FREQ_TICKS]
    y_labels = [f"{f / 1000:g}" for f in FREQ_TICKS]

    im = None
    for j, (ax, spec, val) in enumerate(zip(axes, specs, sweep_vals)):
        im = ax.imshow(
            (spec - vmax) * NATS_TO_DB, aspect="auto", origin="lower",
            vmin=db_floor, vmax=0.0, cmap="magma",
            extent=(0.0, DURATION_SEC, -0.5, spec.shape[0] - 0.5),
            interpolation="nearest",
        )
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["0", "1", "2", "3"])
        ax.set_xlabel("Time (s)")
        ax.set_title(f"$p = {val:.2f}$", pad=3)
        ax.grid(False)
    # The axes share y (subplots(sharey=True)), so the ticks are set once and
    # the inner panels hide their labels automatically.
    axes[0].set_yticks(y_ticks)
    axes[0].set_yticklabels(y_labels)
    axes[0].set_ylabel("Frequency (kHz)")
    return im


def save_per_synth_figure(synth_name: str, audios: np.ndarray,
                          pinfo: dict, out_dir: Path) -> Path:
    """Save the 1-row × 5-col strip for one synthesizer at the JAES
    two-column print width (170 mm)."""
    FS.apply()
    fig, axes = plt.subplots(1, 5, figsize=FS.size("double", 44),
                             layout="constrained", sharey=True)
    im = plot_sweep_row(axes, audios, SWEEP_VALS)
    cbar = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.01,
                        aspect=12)
    cbar.set_label("Level re max. (dB)")
    cbar.set_ticks([-40, -30, -20, -10, 0])

    # No figure title and no row label: the LaTeX caption carries the
    # backend, the swept parameter and its score.
    out = out_dir / f"{synth_name}_sweep_spectrograms.png"
    return FS.save(fig, out, "double")


# ── Cached sweep audio (written by 10_export_sweep_audio.py) ───────────────────

def _safe(name: str) -> str:
    """Folder-name sanitising of 10_export_sweep_audio.py."""
    return re.sub(r"[^\w.\-]", "_", name)


def load_cached_sweep(synth_name: str, param_name: str,
                      sweep_vals: list[float] = SWEEP_VALS) -> np.ndarray:
    """Read the conditioned sweep clips that 10_export_sweep_audio.py wrote
    for this parameter, one per sweep value. Returns [len(sweep_vals), N].

    A folder may hold both a 5-step and a 101-step export; the files are
    named by value, and the lowest-numbered file per value (the 5-step one
    where both exist) is taken. On the deterministic engines both are
    bit-identical renders of the same parameter vector."""
    root    = RESULTS_ROOT / synth_name / "audio_cache_sweep"
    folders = sorted(root.glob(f"p*_{_safe(param_name)}"))
    if not folders:
        raise FileNotFoundError(
            f"No cached sweep audio for {param_name} under {root}.\n"
            f"Run: python 10_export_sweep_audio.py --synth {synth_name} "
            f"--params {param_name} --steps 5")
    clips = []
    for v in sweep_vals:
        files = sorted(folders[0].glob(f"sweep*_v{v:.4f}.wav"))
        if not files:
            raise FileNotFoundError(
                f"{folders[0]} has no clip for p = {v:.4f}; re-export with "
                f"10_export_sweep_audio.py --steps 5")
        sr, data = wavfile.read(str(files[0]))
        if sr != SAMPLE_RATE:
            raise ValueError(f"{files[0]}: {sr} Hz, expected {SAMPLE_RATE} Hz")
        if data.dtype == np.int16:
            clip = data.astype(np.float32) / 32767.0
        elif data.dtype == np.float32:
            clip = data
        else:
            raise ValueError(f"{files[0]}: unexpected WAV sample type {data.dtype}")
        clips.append(clip if clip.ndim == 1 else clip.mean(axis=1))
        print(f"    cached p={v:.2f}: {files[0].name}")
    return np.stack(clips)


# ── Combined 5×5 figure ────────────────────────────────────────────────────────

def save_combined_figure(all_data: list[dict], out_dir: Path) -> Path:
    """
    Save a 5-row × 5-col figure with all synths.
    all_data: list of dicts with keys: synth_name, pinfo, audios
    """
    n_synths = len(all_data)
    n_vals   = len(SWEEP_VALS)

    fig = plt.figure(figsize=(14, 2.4 * n_synths + 0.6))
    gs  = gridspec.GridSpec(
        n_synths, n_vals,
        figure=fig,
        hspace=0.55,
        wspace=0.05,
        left=0.13, right=0.97,
        top=0.93, bottom=0.05,
    )

    # Column headers
    for j, v in enumerate(SWEEP_VALS):
        ax = fig.add_subplot(gs[0, j])
        ax.set_title(f"$p = {v:.2f}$", fontsize=9, pad=4)

    for row_idx, entry in enumerate(all_data):
        sname  = entry["synth_name"]
        pinfo  = entry["pinfo"]
        audios = entry["audios"]
        display = _DISPLAY_NAME[sname]

        specs, vmin, vmax = _shared_specs(audios, n_vals)

        for col_idx, (spec, val) in enumerate(zip(specs, SWEEP_VALS)):
            ax = fig.add_subplot(gs[row_idx, col_idx])

            im = ax.imshow(
                spec, aspect="auto", origin="lower",
                vmin=vmin, vmax=vmax, cmap="magma",
            )
            ax.set_xticks([])
            ax.set_yticks([])

            # Only first column gets row label
            if col_idx == 0:
                ax.set_ylabel(
                    f"{display}\n"
                    f"{pinfo['param_label']}\n"
                    f"${pinfo['score_label']}$={pinfo['score']:.3g}",
                    fontsize=7, labelpad=4,
                )

            # Only last column gets colorbar
            if col_idx == n_vals - 1:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                             format="%.0f", label="dB")

            # Only first row gets column headers
            if row_idx == 0:
                ax.set_title(f"$p = {val:.2f}$", fontsize=9, pad=3)

    fig.suptitle(
        "",
        fontsize=9.5, y=0.995,
    )

    out = out_dir / "all_sweep_spectrograms.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved combined figure: {out}")
    return out


# ── Per-synth runner ───────────────────────────────────────────────────────────

def run_one(synth_name: str, sf2: str | None,
            device: str, fig_dir: Path, rank_by: str,
            split: bool = False, from_cache: bool = False) -> dict | None:
    display = _DISPLAY_NAME[synth_name]
    print(f"\n{'='*60}")
    print(f"  {display}  —  Sweep Spectrograms")
    print(f"{'='*60}")

    pinfo = load_rank1(synth_name, rank_by)
    print(
        f"  Rank-1 parameter ({pinfo['score_label']}): {pinfo['param_name']}"
        f"   {pinfo['score_label']}={pinfo['score']:.4g}"
    )

    if from_cache:
        print("  Reading the exported sweep clips (no rendering) ...")
        audios = load_cached_sweep(synth_name, pinfo["param_name"], SWEEP_VALS)
    else:
        print(f"  Initialising {display} ...")
        try:
            synth = make_synth(synth_name, sf2=sf2, device=device)
        except (RuntimeError, ImportError, OSError) as exc:
            print(f"  ERROR: {exc}\n  Skipping {display}.")
            return None
        print(f"  {synth}")
        if synth_name == "fluidsynth":
            # preset selected and read back as render() does (raises if absent)
            print(f"  FluidSynth   : {synth.describe()}")

        try:
            param_idx = find_param_idx(synth, pinfo["param_name"])
        except ValueError:
            print(f"  WARNING: param not found by name — using rank index {pinfo['rank'] - 1}")
            param_idx = pinfo["rank"] - 1

        print(f"  Rendering 5 audio clips (param_idx={param_idx}) ...")
        audios = render_sweep(synth, param_idx, SWEEP_VALS)

    # Print RMS per sweep value
    for j, v in enumerate(SWEEP_VALS):
        rms = float(np.sqrt(np.mean(audios[j].astype(np.float64) ** 2)))
        print(f"    p={v:.2f}  RMS={rms:.5f}")

    save_per_synth_figure(synth_name, audios, pinfo, fig_dir)
    if split:
        save_split_figures(synth_name, audios, pinfo, fig_dir)

    return {"synth_name": synth_name, "pinfo": pinfo, "audios": audios}


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Sweep spectrogram grids per synthesizer (new pipeline)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--synth", default="torchsynth",
        choices=ALL_SYNTHS,
        help="Synthesizer to process (default: torchsynth).",
    )
    p.add_argument(
        "--all", action="store_true",
        help="Process all 5 synthesizers and also produce the combined figure.",
    )
    p.add_argument(
        "--rank-by", default="s", choices=["s", "v"],
        help="Rank-1 source: 's' = Sweep Test S_i (default), 'v' = Variance Test V_i.",
    )
    p.add_argument(
        "--split", action="store_true",
        help="Also save each of the 5 sweep-value spectrograms as its own\n"
             "PNG per synth (<synth>_spec_p000..p100.png), shared scale.",
    )
    p.add_argument(
        "--from-cache", action="store_true",
        help="Build the strips from the WAVs that 10_export_sweep_audio.py\n"
             "wrote (results_v2/<synth>/audio_cache_sweep/) instead of\n"
             "rendering; no synthesizer is loaded.",
    )
    p.add_argument(
        "--sf2", default=None,
        metavar="PATH",
        help="SoundFont (.sf2) path for FluidSynth.",
    )
    p.add_argument(
        "--device", default="cpu",
        help="Torch device for TorchSynth (default: cpu).",
    )
    return p.parse_args()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args    = parse_args()
    fig_dir = PROJ_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    synths_to_run = ALL_SYNTHS if args.all else [args.synth]

    log_path = runlog.start("04_sweep_spectrograms",
                            tag=("all" if args.all else args.synth) + f"_{args.rank_by}"
                                + ("_cache" if args.from_cache else ""))
    print(f"  Log file: {log_path}")
    print("=" * 60)
    print("  Sweep Spectrogram Grids")
    print(f"  Audio source : {'exported sweep WAVs (no rendering)' if args.from_cache else 'rendered now'}")
    print(f"  Rank-1 by    : {_RANK_SOURCES[args.rank_by][2]}")
    print(f"  Sweep values : {SWEEP_VALS}")
    print(f"  Synthesizers : {synths_to_run}")
    print("=" * 60)

    all_data = []
    for sname in synths_to_run:
        try:
            result = run_one(sname, sf2=args.sf2, device=args.device,
                             fig_dir=fig_dir, rank_by=args.rank_by,
                             split=args.split, from_cache=args.from_cache)
            if result is not None:
                all_data.append(result)
        except Exception as exc:
            print(f"\n  FATAL ERROR for {sname}: {exc}")
            import traceback
            traceback.print_exc()

    if args.all and len(all_data) > 1:
        print(f"\n{'='*60}")
        print("  Building combined 5×5 figure ...")
        save_combined_figure(all_data, fig_dir)

    print(f"\n{'='*60}")
    print("  Done.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
