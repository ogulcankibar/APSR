# APSR Code — Pipeline Details

Analysis pipeline for **Automated Parameter Sensitivity Ranking in Audio
Synthesis** (see the repository-root README for the overview and the
headline results). Run every script from this folder.

## Scripts

| Script | What it does |
|---|---|
| `00_selftest_phase1.py` | Checks `conditioning.py` and `metrics.py` on synthetic signals (no backend). |
| `00_smoke_test.py` | Fast check of all backends before a long run: render sanity, noise floor, mini Sweep and Variance pipelines, runtime estimate. For FluidSynth it also prints the configuration and the preset. |
| `01_perturbation_sensitivity.py` | **Sweep Test.** 101-step one-at-a-time sweep per parameter; reference = the in-sweep clip at the 0.5 anchor; render-noise gate. S_i = mean of the five per-descriptor deviations, each min–max normalised across parameters. → `results_v2/<synth>/perturbation_sensitivity.csv` |
| `02_sobol_variance.py` | **Variance Test.** K = 128 deterministic excitations per parameter (unscrambled 1-D Sobol points); V = summed per-cell variance of each descriptor map. Exports every clip as 16-bit WAV. → `sobol_variance_K128.csv`, `audio_cache_K128/` |
| `03_correlation_validation.py` | Spearman ρ between S and V, for the log-STFT V and the five-map aggregate V_agg. → `validation_summary_K128.csv`, `<synth>/validation_pairs_K128.csv`, rank-agreement figures |
| `04_sweep_spectrograms.py` | Spectrogram strips of each backend's rank-1 parameter at p = 0, 0.25, 0.5, 0.75, 1. Renders audio; `--from-cache` builds them from the WAVs of script 10 instead. |
| `05_review_ablations.py` | Leave-one-descriptor-out and percentile/rank alternatives to the min–max scaling (post-processing). |
| `06_gain_like_flags.py` | Audit of the exported Variance Test clips: silent clips, mute transitions, gain-like flags, and a timbre-only ranking. |
| `07_ablation_compare.py` | Compares an ablation run with the canonical run (Spearman, Kendall, largest rank movers). |
| `08_paper_charts.py` | Concentration, excitation-budget and functional-family charts. |
| `09_parameter_reference.py` | Per-parameter reference → `results_v2/parameter_reference.csv`, `../PARAMETERS.md`, `results_v2/parameter_ranges.tex`. |
| `10_export_sweep_audio.py` | Exports Sweep Test clips as WAV (renders audio). → `<synth>/audio_cache_sweep/` |
| `11_top15_tables.py` | Top-15 tables per backend (Markdown + LaTeX). |
| `12_sobol_schematic.py` | Variance Test schematic figure (pure drawing). |
| `13_window_reanalysis.py` | Variance Test on a time window of the exported clips (no rendering). |
| `14_fluidsynth_repeat_check.py` | FluidSynth repeatability check: sweeps of three controls that cannot change the sound in this setup, repeated in fresh processes, every render logged (renders audio). |
| `16_fluidsynth_generator_check.py` | Verifies the SoundFont generator mapping, each generator at p = 0 and 1 (renders audio). |
| `17_make_trigger_midi.py` | Writes the second-pitch trigger files (A2, A5) from the A4 file. |
| `19_e6_patch_check.py` | FM and additive Pedalboard patches: lists controls that change nothing (renders audio). → `results_v2/<patch>/patch_check.csv` |
| `20_architecture_compare.py` | Subtractive vs FM vs additive Pedalboard patches: ranks of the 28 shared controls and their agreement. → `results_v2/architecture_compare*.csv` |

## Options of 01 and 02

Every non-default option adds a suffix to all outputs, so an ablation run
never overwrites the canonical results. Script 02 adds `_K<K>` to every file.

| Option | Meaning | Suffix |
|---|---|---|
| `--no-conditioning` | skip the −23 LUFS loudness normalisation (exact clip length kept) | `_nocond` |
| `--anchor A` (01) | background value and sweep reference at A | `_aNN` |
| `--n-sweep G` (01) | sweep grid size | `_GNN` |
| `--n-sobol K` (02) | excitation budget | `_K<K>` |
| `--floor-pairs N` | noise floor = per-descriptor maximum over N baseline pairs | `_fpN` |
| `--note 45` / `--note 81` | second pitch, A2 / A5 (run 17 first) | `_n45` / `_n81` |
| `--clip-sec T` | analyse only the first T s of each clip (clips are still rendered for 3 s) | `_c<10T>`, e.g. `_c15` |
| `--sf2-preset P`, `--sf2-bank B` | FluidSynth preset and bank | `_pr<PPP>`, `_b<B>` |
| `--fs-offline` [`--fs-generators`] | FluidSynth: force offline rendering, optionally with the generator offsets (the defaults already render offline with the offsets applied) | `_offline`, `_offline_gen` |

Other options: `--synth`, `--device` (TorchSynth, default `cpu`), `--sf2`
(FluidSynth SoundFont), `--resume` (continue from the per-parameter
checkpoint), `--refinalize` (rebuild CSV and figure from a finished
checkpoint without rendering), `--no-export` (02: skip the WAV export).
FluidSynth jobs run in a worker subprocess that is restarted after a native
crash.

## Shared modules

- `conditioning.py` — standard trigger (A4, velocity 64, 1 s note in a 3 s
  clip at 48 kHz, 144,000 samples), −23 LUFS normalisation (EBU R128, −70
  LUFS gate), anchor vector, the FluidSynth controls fixed by the trigger
  (`TRIGGER_PINNED`) and the parameters a wrapper never passes to the sound
  (`NOT_CONNECTED`); both are excluded from the analysis.
- `metrics.py` — the five spectral descriptors (log-STFT 1024/256 Hann;
  log-mel 128 bands, 20–8000 Hz; 40 MFCCs; RMS envelope; spectral centroid),
  deviations, noise gate, variance maps.
- `param_ranges.py` — physical range, mapping from [0, 1] and value at 0.5
  of every wrapper parameter; `check()` compares them with the wrappers.
- `param_display.py` — readable parameter labels for the figures.
- `figure_style.py` — figures drawn at print width (82 mm column, 170 mm
  page), text ≥ 8 pt, 600 dpi PNG; every save is audited and logged to
  `results_v2/figure_audit.csv`.
- `runlog.py` — every script mirrors its console transcript to `logs/`.
- `synths/` — the backend wrappers, all with the same `render(params)`
  interface (the five paper patches plus the FM and additive Pedalboard
  patches). `torchsynth_differentiable.py` implements the TorchSynth Voice:
  a 78-value input whose indices 10–11 are the MIDI-driven keyboard values,
  so 76 parameters are analysed.

## Environment

Python 3.9 (results produced with 3.9.13), `pip install -r requirements.txt`.
The backends also need Csound 6.18.1, the FluidSynth library 2.5.5 and a
General MIDI SoundFont (`--sf2` or `FLUIDSYNTH_SF2`); a CUDA build of
PyTorch is optional (`--device cuda`). All seeds are fixed at 42 and the
excitation sequence is unscrambled.
