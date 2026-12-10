# APSR — Automated Parameter Sensitivity Ranking in Audio Synthesis

Code, result tables, run logs, figures and the per-parameter reference for the paper

> **Automated Parameter Sensitivity Ranking in Audio Synthesis**
> Oğulcan Kibar, Barış Özcan — Bahçeşehir University

The exported audio clips are archived on Zenodo:
<https://doi.org/10.5281/zenodo.24907096>.

## What this is

A two-stage procedure that ranks the parameters of a
software synthesizer by their influence on the audio output. Every
synthesizer is treated as a black box from `[0,1]^N` to audio:

1. **Standard trigger and loudness normalisation.** A4 (MIDI 69), velocity 64,
   a 1 s note in a 3 s clip at 48 kHz (144,000 samples). Every clip is
   normalised to −23 LUFS (EBU R128), so a pure level change cannot pass for a
   change of timbre.
2. **Five spectral descriptors.** Log-STFT, log-mel, MFCC, RMS envelope and
   spectral centroid.
3. **Sweep Test (S_i).** A 101-step one-at-a-time sweep per parameter, scored
   as the deviation from the in-sweep clip at the 0.5 anchor.
4. **Variance Test (V_i).** 128 deterministic excitations per parameter (the
   unscrambled one-dimensional Sobol sequence), scored as the summed per-cell
   variance of the descriptor maps. Script, file and folder names keep the
   older name `sobol`.
5. **Agreement.** The Spearman rank correlation between the two rankings,
   per backend, as a check of internal consistency.

Five synthesis frameworks are analysed, each through one patch (one
SoundFont preset for FluidSynth): TorchSynth, Pyo, Pedalboard, Csound and
FluidSynth. A patch with N parameters costs N × (101 + 128) renders.

| Backend | N analysed | ρ(S, V) | ρ(S, V_agg) |
|---|---:|---:|---:|
| TorchSynth | 76 | 0.922 | 0.857 |
| Pyo | 51 | 0.814 | 0.817 |
| Pedalboard | 55 | 0.919 | 0.948 |
| Csound | 48 | 0.840 | 0.948 |
| FluidSynth | 48 | 0.991 | 0.995 |

`V` is the log-STFT variance and `V_agg` the aggregate of the five descriptor
maps (K = 128; `Code/results_v2/validation_summary_K128.csv`). Not analysed:
the parameters a wrapper exposes but never passes to the sound (five in Pyo,
one in Pedalboard, four in Csound) and the two FluidSynth controls fixed by
the trigger (note velocity and channel volume).

## Repository layout

```
Code/
  00_selftest_phase1.py … 20_architecture_compare.py   pipeline scripts (see Code/README.md)
  conditioning.py, metrics.py, param_ranges.py, …       shared modules
  synths/                  backend wrappers
  torchsynth_differentiable.py   TorchSynth Voice used by the TorchSynth wrapper
  data/00_MIDI_FILES/      trigger MIDI files (A4; A2 and A5 for the second-pitch check)
  results_v2/              all result tables (CSV) and the generated LaTeX/Markdown tables
  logs/                    transcript of every pipeline run
  requirements.txt
figures/                   figures (PNG, 600 dpi)
PARAMETERS.md              per-parameter reference: range, mapping, value at the anchor,
                           both scores and both ranks
```

## Reproducing

```
python -m venv .venv
#   Windows:      .venv\Scripts\activate
#   Linux/macOS:  source .venv/bin/activate
pip install -r Code/requirements.txt
cd Code
python 00_smoke_test.py                                    # sanity check of all backends
python 01_perturbation_sensitivity.py --synth torchsynth   # Sweep Test
python 02_sobol_variance.py           --synth torchsynth   # Variance Test (also exports the clips)
#   repeat 01 and 02 with --synth pyo | pedalboard | csound | fluidsynth
python 03_correlation_validation.py                        # validation of all five backends
```

Besides the pip packages, the backends need Csound 6.18.1, the FluidSynth
library 2.5.5 and a General MIDI SoundFont. The paper uses `sf_GMbank.sf2`
as distributed with Csound 6.18.1 (bank 0, program 0); pass it with
`--sf2 /path/to/sf_GMbank.sf2` or set the `FLUIDSYNTH_SF2` environment
variable. TorchSynth runs on the CPU by default; add `--device cuda` with a
CUDA build of PyTorch. The paper's runs used Python 3.9.13.

All seeds are fixed at 42 and the excitation sequence is unscrambled and
deterministic. TorchSynth, Pedalboard, Csound and FluidSynth (rendered
offline, without an audio driver) produce identical clips from run to run;
Pyo seeds its noise generator from the clock, so its renders vary slightly
between runs. Long runs checkpoint after every parameter (`--resume`) and
can rebuild their tables from a finished checkpoint without rendering
(`--refinalize`). FluidSynth runs restart their worker process after a
native crash.

## Audio data

The exported clips are archived at <https://doi.org/10.5281/zenodo.24907096>,
one ZIP archive per backend (about 12.3 GB to download, 17.9 GB extracted):
every clip of the Variance Test (16-bit WAV, `audio_cache_K128/`), the Sweep
Test exports (`audio_cache_sweep/`) and, for FluidSynth, the second preset's
clips and the repeat-check renders, each with the backend's result tables
(the same CSV files as here). The archives of the FM and additive patches hold
their result tables only. Each archive extracts to a folder named after its
backend: extract them into `Code/results_v2/` to run the scripts that read the
audio (`06_gain_like_flags.py`, `13_window_reanalysis.py`,
`04_sweep_spectrograms.py --from-cache`).

## Citing

Please cite the paper above.
