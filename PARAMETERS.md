# Parameter reference

Supplementary material for **Automated Parameter Sensitivity Ranking in Audio Synthesis**.

Every analysed parameter of every backend, ordered by its Sweep Test rank, with its physical range, its mapping from the normalised value p in `[0,1]`, its value at the anchor p = 0.5, both scores, both ranks and the rank gap between the two tests. Ranges and mappings are those the wrapper code implements (`Code/param_ranges.py`); the supplementary material prints them per patch (Tables S9–S13).

Variance Test results are the canonical `K128` run. `inert` marks a numerically zero variance (the exported clips are mutually identical); `mute` marks a parameter that renders silence somewhere in its range. Ranks are average ranks, so tied parameters share a fractional rank.

## TorchSynth (76 parameters)

| S rank | Parameter | Identifier | Range | Mapping | At p = 0.5 | S_i | V rank | V (log-STFT) | gap | inert | mute |
|---:|---|---|---|---|---|---:|---:|---:|---:|:--:|:--:|
| 1.0 | osc-2 tuning | `vco2.tuning` | ±24 st | linear | 0 st | 0.876 | 1.0 | 723260 | +0.0 |  |  |
| 2.0 | osc-2 mod depth | `vco2.mod_depth` | ±96 st | symmetric power, \|2p − 1\|⁵ | 0 st | 0.794 | 2.0 | 604826 | +0.0 |  |  |
| 3.5 | env-1 release | `adsr1.release` | 0–5 s | power, p² | 1.25 s | 0.635 | 4.5 | 199934 | -1.0 |  |  |
| 3.5 | env-2 release | `adsr2.release` | 0–5 s | power, p² | 1.25 s | 0.635 | 4.5 | 199934 | -1.0 |  |  |
| 5.5 | LFO-1 level env release | `lfo1_amp.release` | 0–5 s | power, p² | 1.25 s | 0.501 | 6.5 | 145313 | -1.0 |  |  |
| 5.5 | LFO-2 level env release | `lfo2_amp.release` | 0–5 s | power, p² | 1.25 s | 0.501 | 6.5 | 145313 | -1.0 |  |  |
| 7.0 | osc-2 initial phase | `vco2.initial_phase` | −π to π rad | linear | 0 rad | 0.437 | 12.0 | 28432.7 | -5.0 |  |  |
| 8.0 | osc-1 initial phase | `vco1.initial_phase` | −π to π rad | linear | 0 rad | 0.420 | 14.0 | 19537.3 | -6.0 |  |  |
| 9.0 | osc-1 tuning | `vco1.tuning` | ±24 st | linear | 0 st | 0.377 | 13.0 | 21103.3 | -4.0 |  |  |
| 10.0 | osc-1 mod depth | `vco1.mod_depth` | ±96 st | symmetric power, \|2p − 1\|⁵ | 0 st | 0.361 | 15.0 | 16995.4 | -5.0 |  |  |
| 11.0 | mixer osc-2 level | `mixer.vco2` | 0–1 | linear | 0.5 | 0.314 | 8.0 | 71261 | +3.0 |  |  |
| 12.0 | mixer noise level | `mixer.noise` | 0–1 | power, p⁴⁰ | ≈ 10⁻¹² | 0.275 | 3.0 | 216574 | +9.0 |  |  |
| 13.0 | mixer osc-1 level | `mixer.vco1` | 0–1 | linear | 0.5 | 0.193 | 20.0 | 6280.1 | -7.0 |  |  |
| 14.5 | mod: env-1 → osc-1 amp | `mm.adsr1_vco1a` | 0–1 | power, p² | 0.25 | 0.134 | 33.5 | 3431.09 | -19.0 |  |  |
| 14.5 | mod: env-2 → osc-1 amp | `mm.adsr2_vco1a` | 0–1 | power, p² | 0.25 | 0.134 | 33.5 | 3431.09 | -19.0 |  |  |
| 16.5 | mod: env-1 → osc-2 amp | `mm.adsr1_vco2a` | 0–1 | power, p² | 0.25 | 0.126 | 35.5 | 3308.34 | -19.0 |  |  |
| 16.5 | mod: env-2 → osc-2 amp | `mm.adsr2_vco2a` | 0–1 | power, p² | 0.25 | 0.126 | 35.5 | 3308.34 | -19.0 |  |  |
| 18.5 | env-2 attack | `adsr2.attack` | 0–2 s | power, p² | 0.5 s | 0.125 | 10.5 | 30489.2 | +8.0 |  |  |
| 18.5 | env-1 attack | `adsr1.attack` | 0–2 s | power, p² | 0.5 s | 0.125 | 10.5 | 30489.2 | +8.0 |  |  |
| 20.0 | osc-2 shape | `vco2.shape` | 0–1 | linear | 0.5 | 0.091 | 9.0 | 31878.4 | +11.0 |  |  |
| 21.5 | LFO-2 level env attack | `lfo2_amp.attack` | 0–2 s | power, p² | 0.5 s | 0.076 | 18.5 | 13885 | +3.0 |  |  |
| 21.5 | LFO-1 level env attack | `lfo1_amp.attack` | 0–2 s | power, p² | 0.5 s | 0.076 | 18.5 | 13885 | +3.0 |  |  |
| 23.5 | env-1 curve | `adsr1.alpha` | 0.1–6 | linear | 3.05 | 0.075 | 16.5 | 14939.7 | +7.0 |  |  |
| 23.5 | env-2 curve | `adsr2.alpha` | 0.1–6 | linear | 3.05 | 0.075 | 16.5 | 14939.7 | +7.0 |  |  |
| 25.5 | mod: LFO-2 → osc-1 amp | `mm.lfo2_vco1a` | 0–1 | power, p² | 0.25 | 0.071 | 53.5 | 1074.39 | -28.0 |  |  |
| 25.5 | mod: LFO-1 → osc-1 amp | `mm.lfo1_vco1a` | 0–1 | power, p² | 0.25 | 0.071 | 53.5 | 1074.39 | -28.0 |  |  |
| 27.5 | mod: LFO-1 → osc-2 amp | `mm.lfo1_vco2a` | 0–1 | power, p² | 0.25 | 0.070 | 43.5 | 1807.27 | -16.0 |  |  |
| 27.5 | mod: LFO-2 → osc-2 amp | `mm.lfo2_vco2a` | 0–1 | power, p² | 0.25 | 0.070 | 43.5 | 1807.27 | -16.0 |  |  |
| 29.5 | LFO-2 frequency | `lfo2.frequency` | 0–20 Hz | power, p⁴ | 1.25 Hz | 0.048 | 21.5 | 6114.56 | +8.0 |  |  |
| 29.5 | LFO-1 frequency | `lfo1.frequency` | 0–20 Hz | power, p⁴ | 1.25 Hz | 0.048 | 21.5 | 6114.56 | +8.0 |  |  |
| 31.5 | LFO-1 rate env attack | `lfo1_rate.attack` | 0–2 s | power, p² | 0.5 s | 0.043 | 31.5 | 3519.9 | +0.0 |  |  |
| 31.5 | LFO-2 rate env attack | `lfo2_rate.attack` | 0–2 s | power, p² | 0.5 s | 0.043 | 31.5 | 3519.9 | +0.0 |  |  |
| 33.5 | LFO-1 initial phase | `lfo1.initial_phase` | −π to π rad | linear | 0 rad | 0.042 | 25.5 | 4084.11 | +8.0 |  |  |
| 33.5 | LFO-2 initial phase | `lfo2.initial_phase` | −π to π rad | linear | 0 rad | 0.042 | 25.5 | 4084.11 | +8.0 |  |  |
| 35.5 | LFO-2 mod depth | `lfo2.mod_depth` | −10 to 20 Hz | symmetric power, \|2p − 1\|² | 5 Hz | 0.041 | 28.0 | 4081.56 | +7.5 |  |  |
| 35.5 | LFO-1 mod depth | `lfo1.mod_depth` | −10 to 20 Hz | symmetric power, \|2p − 1\|² | 5 Hz | 0.041 | 27.0 | 4081.57 | +8.5 |  |  |
| 37.5 | LFO-1 level env curve | `lfo1_amp.alpha` | 0.1–6 | linear | 3.05 | 0.040 | 23.5 | 5738.17 | +14.0 |  |  |
| 37.5 | LFO-2 level env curve | `lfo2_amp.alpha` | 0.1–6 | linear | 3.05 | 0.040 | 23.5 | 5738.17 | +14.0 |  |  |
| 39.5 | LFO-2 rate env curve | `lfo2_rate.alpha` | 0.1–6 | linear | 3.05 | 0.038 | 29.5 | 3521.59 | +10.0 |  |  |
| 39.5 | LFO-1 rate env curve | `lfo1_rate.alpha` | 0.1–6 | linear | 3.05 | 0.038 | 29.5 | 3521.59 | +10.0 |  |  |
| 41.5 | LFO-2 rate env sustain | `lfo2_rate.sustain` | 0–1 | linear | 0.5 | 0.034 | 37.5 | 2601.43 | +4.0 |  |  |
| 41.5 | LFO-1 rate env sustain | `lfo1_rate.sustain` | 0–1 | linear | 0.5 | 0.034 | 37.5 | 2601.43 | +4.0 |  |  |
| 43.5 | env-1 sustain | `adsr1.sustain` | 0–1 | linear | 0.5 | 0.032 | 41.5 | 1813.35 | +2.0 |  |  |
| 43.5 | env-2 sustain | `adsr2.sustain` | 0–1 | linear | 0.5 | 0.032 | 41.5 | 1813.35 | +2.0 |  |  |
| 45.5 | LFO-2 rate env release | `lfo2_rate.release` | 0–5 s | power, p² | 1.25 s | 0.024 | 51.5 | 1160.95 | -6.0 |  |  |
| 45.5 | LFO-1 rate env release | `lfo1_rate.release` | 0–5 s | power, p² | 1.25 s | 0.024 | 51.5 | 1160.95 | -6.0 |  |  |
| 47.5 | LFO-2 rev-saw mix | `lfo2.rsaw` | 0–1 | linear | 0.5 | 0.022 | 49.5 | 1367.69 | -2.0 |  |  |
| 47.5 | LFO-1 rev-saw mix | `lfo1.rsaw` | 0–1 | linear | 0.5 | 0.022 | 49.5 | 1367.69 | -2.0 |  |  |
| 49.5 | LFO-1 saw mix | `lfo1.saw` | 0–1 | linear | 0.5 | 0.022 | 47.5 | 1382.94 | +2.0 |  |  |
| 49.5 | LFO-2 saw mix | `lfo2.saw` | 0–1 | linear | 0.5 | 0.022 | 47.5 | 1382.94 | +2.0 |  |  |
| 51.5 | LFO-1 square mix | `lfo1.sqr` | 0–1 | linear | 0.5 | 0.018 | 45.5 | 1470.85 | +6.0 |  |  |
| 51.5 | LFO-2 square mix | `lfo2.sqr` | 0–1 | linear | 0.5 | 0.018 | 45.5 | 1470.85 | +6.0 |  |  |
| 53.5 | LFO-1 rate env decay | `lfo1_rate.decay` | 0–2 s | power, p² | 0.5 s | 0.018 | 39.5 | 2079.01 | +14.0 |  |  |
| 53.5 | LFO-2 rate env decay | `lfo2_rate.decay` | 0–2 s | power, p² | 0.5 s | 0.018 | 39.5 | 2079.01 | +14.0 |  |  |
| 55.5 | LFO-2 level env sustain | `lfo2_amp.sustain` | 0–1 | linear | 0.5 | 0.013 | 55.0 | 595.55 | +0.5 |  |  |
| 55.5 | LFO-1 level env sustain | `lfo1_amp.sustain` | 0–1 | linear | 0.5 | 0.013 | 56.0 | 595.549 | -0.5 |  |  |
| 57.5 | env-2 decay | `adsr2.decay` | 0–2 s | power, p² | 0.5 s | 0.007 | 57.5 | 224.722 | +0.0 |  |  |
| 57.5 | env-1 decay | `adsr1.decay` | 0–2 s | power, p² | 0.5 s | 0.007 | 57.5 | 224.722 | +0.0 |  |  |
| 59.5 | LFO-1 sine mix | `lfo1.sin` | 0–1 | linear | 0.5 | 0.006 | 59.5 | 164.315 | +0.0 |  |  |
| 59.5 | LFO-2 sine mix | `lfo2.sin` | 0–1 | linear | 0.5 | 0.006 | 59.5 | 164.315 | +0.0 |  |  |
| 61.5 | LFO-2 triangle mix | `lfo2.tri` | 0–1 | linear | 0.5 | 0.005 | 61.5 | 154.325 | +0.0 |  |  |
| 61.5 | LFO-1 triangle mix | `lfo1.tri` | 0–1 | linear | 0.5 | 0.005 | 61.5 | 154.325 | +0.0 |  |  |
| 63.5 | LFO-2 level env decay | `lfo2_amp.decay` | 0–2 s | power, p² | 0.5 s | 0.004 | 64.0 | 94.4934 | -0.5 |  |  |
| 63.5 | LFO-1 level env decay | `lfo1_amp.decay` | 0–2 s | power, p² | 0.5 s | 0.004 | 63.0 | 94.4936 | +0.5 |  |  |
| 70.5 | mod: LFO-1 → osc-2 pitch | `mm.lfo1_vco2p` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: LFO-1 → osc-1 pitch | `mm.lfo1_vco1p` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: env-2 → osc-2 pitch | `mm.adsr2_vco2p` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: LFO-1 → noise amp | `mm.lfo1_noisea` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: env-2 → osc-1 pitch | `mm.adsr2_vco1p` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: env-1 → noise amp | `mm.adsr1_noisea` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: env-1 → osc-2 pitch | `mm.adsr1_vco2p` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: env-2 → noise amp | `mm.adsr2_noisea` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: env-1 → osc-1 pitch | `mm.adsr1_vco1p` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: LFO-2 → osc-2 pitch | `mm.lfo2_vco2p` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: LFO-2 → noise amp | `mm.lfo2_noisea` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |
| 70.5 | mod: LFO-2 → osc-1 pitch | `mm.lfo2_vco1p` | 0–1 | power, p² | 0.25 | 0.000 | 70.5 | 2.10891e-23 | +0.0 | x |  |

## Pyo (51 parameters)

| S rank | Parameter | Identifier | Range | Mapping | At p = 0.5 | S_i | V rank | V (log-STFT) | gap | inert | mute |
|---:|---|---|---|---|---|---:|---:|---:|---:|:--:|:--:|
| 1.0 | amp env release | `amp.release` | 0–5 s | linear, ≥ 2 ms | 2.5 s | 0.954 | 2.0 | 1.24468e+06 | -1.0 |  |  |
| 2.0 | filter type | `flt.type` | LP, HP | 2 steps (HP from 0.5) | HP | 0.600 | 1.0 | 1.52871e+06 | +1.0 |  |  |
| 3.0 | filter resonance | `flt.resonance` | 0–0.9 (Q 0.5–18) | linear | 0.45 (Q 9) | 0.431 | 3.0 | 292583 | +0.0 |  |  |
| 4.0 | delay mix | `del.mix` | 0–1 | linear | 0.5 | 0.286 | 4.0 | 145461 | +0.0 |  |  |
| 5.0 | delay time | `del.time` | 0.01–1 s | linear | 0.505 s | 0.223 | 39.0 | 0 | -34.0 | x |  |
| 6.0 | distortion mix | `dist.mix` | 0–1 | linear | 0.5 | 0.035 | 7.0 | 52991.7 | -1.0 |  |  |
| 7.0 | master volume | `master.volume` | 0.1–1 | linear | 0.55 | 0.031 | 5.0 | 75206.7 | +2.0 |  |  |
| 8.0 | filter cutoff | `flt.cutoff` | 200–8000 Hz | logarithmic | 1265 Hz | 0.026 | 8.0 | 34284.5 | +0.0 |  |  |
| 9.0 | amp env attack | `amp.attack` | 0–2 s | linear, ≥ 2 ms | 1 s | 0.025 | 6.0 | 55155.8 | +3.0 |  |  |
| 10.0 | mod env attack | `mod.attack` | 0–2 s | linear, ≥ 2 ms | 1 s | 0.019 | 10.0 | 23817.9 | +0.0 |  |  |
| 11.0 | mixer noise level | `mix.noise` | 0–0.5 | linear | 0.25 | 0.016 | 9.0 | 25500.1 | +2.0 |  |  |
| 12.0 | filter env depth | `flt.env_depth` | 0–4000 Hz | linear | 2000 Hz | 0.013 | 11.0 | 20402.3 | +1.0 |  |  |
| 13.0 | mod env depth | `mod.depth` | 0–4000 Hz | linear | 2000 Hz | 0.012 | 12.0 | 18996.1 | +1.0 |  |  |
| 14.0 | osc-2 detune (coarse) | `osc2.detune_c` | ±12 st | linear | 0 st | 0.011 | 15.0 | 4684.09 | -1.0 |  |  |
| 15.0 | osc-1 detune (fine) | `osc1.detune_f` | ±1 st | linear | 0 st | 0.009 | 17.0 | 4044.45 | -2.0 |  |  |
| 16.0 | chorus mix | `cho.mix` | 0–1 | linear | 0.5 | 0.007 | 24.0 | 557.329 | -8.0 |  |  |
| 17.0 | osc-2 waveform | `osc2.wave` | 0–1 | linear | 0.5 | 0.005 | 39.0 | 0 | -22.0 | x |  |
| 18.0 | osc-1 detune (coarse) | `osc1.detune_c` | ±12 st | linear | 0 st | 0.004 | 14.0 | 5687.99 | +4.0 |  |  |
| 19.0 | reverb level | `rev.level` | 0–0.7 | linear | 0.35 | 0.004 | 25.0 | 137.569 | -6.0 |  |  |
| 20.0 | osc-1 octave | `osc1.octave` | −2 to +2 oct | 5 steps (rounded at 0.125, 0.375, 0.625, 0.875) | 0 oct | 0.004 | 23.0 | 680.589 | -3.0 |  |  |
| 21.0 | osc-2 octave | `osc2.octave` | −2 to +2 oct | 5 steps (rounded at 0.125, 0.375, 0.625, 0.875) | 0 oct | 0.004 | 22.0 | 786.059 | -1.0 |  |  |
| 22.0 | master tune | `master.tune` | ±12 st | linear | 0 st | 0.003 | 13.0 | 12969 | +9.0 |  |  |
| 23.0 | osc-1 waveform | `osc1.wave` | 0–1 | linear | 0.5 | 0.003 | 20.0 | 1135.58 | +3.0 |  |  |
| 24.0 | osc-2 level | `osc2.amplitude` | 0–0.8 | linear | 0.4 | 0.003 | 26.0 | 34.64 | -2.0 |  |  |
| 25.0 | LFO-2 flt depth | `lfo2.flt_depth` | 0–2000 Hz | linear | 1000 Hz | 0.003 | 39.0 | 0 | -14.0 | x |  |
| 26.0 | filter key follow | `flt.key_follow` | 0–1 | linear | 0.5 | 0.002 | 39.0 | 0 | -13.0 | x |  |
| 27.0 | distortion slope | `dist.slope` | 0–1 | linear | 0.5 | 0.002 | 18.0 | 3310.03 | +9.0 |  |  |
| 39.5 | distortion drive | `dist.drive` | 0–0.95 | linear | 0.475 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | amp env sustain | `amp.sustain` | 0–1 | linear | 0.5 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | distortion input gain | `dist.input_gain` | 0.1–4 × | linear | 2.05 × | 0.000 | 19.0 | 1492.02 | +20.5 |  |  |
| 39.5 | chorus feedback | `cho.feedback` | 0–0.8 | linear | 0.4 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | amp env decay | `amp.decay` | 0–2 s | linear, ≥ 2 ms | 1 s | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | mixer osc1 | `mix.osc1` | 0–1 | linear | 0.5 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | LFO-2 onset delay | `lfo2.delay` | 0–2 s | linear | 1 s | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | LFO-2 rate | `lfo2.rate` | 0.1–20 Hz | linear | 10.05 Hz | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | LFO-2 waveform | `lfo2.wave` | 4 shapes | 4 steps (at 0.251, 0.501, 0.752) | saw down | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | LFO-1 onset delay | `lfo1.delay` | 0–2 s | linear | 1 s | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | LFO-1 pitch depth | `lfo1.pitch_depth` | 0–4 st | linear | 2 st | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | LFO-1 rate | `lfo1.rate` | 0.1–20 Hz | linear | 10.05 Hz | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | LFO-1 waveform | `lfo1.wave` | 4 shapes | 4 steps (at 0.251, 0.501, 0.752) | saw down | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | LFO-1 amp depth | `lfo1.amp_depth` | 0–0.5 | linear | 0.25 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | delay feedback | `del.feedback` | 0–0.9 | linear | 0.45 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | chorus depth | `cho.depth` | 0–0.5 | linear | 0.25 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | osc-1 level | `osc1.amplitude` | 0–0.8 | linear | 0.4 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | mixer osc2 | `mix.osc2` | 0–1 | linear | 0.5 | 0.000 | 21.0 | 960.144 | +18.5 |  |  |
| 39.5 | mod env sustain | `mod.sustain` | 0–1 | linear | 0.5 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | mod env release | `mod.release` | 0–5 s | linear, ≥ 2 ms | 2.5 s | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | mod env decay | `mod.decay` | 0–2 s | linear, ≥ 2 ms | 1 s | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | osc-2 detune (fine) | `osc2.detune_f` | ±1 st | linear | 0 st | 0.000 | 16.0 | 4501.63 | +23.5 |  |  |
| 39.5 | reverb damping | `rev.damp` | 0–1 | linear | 0.5 | 0.000 | 39.0 | 0 | +0.5 | x |  |
| 39.5 | reverb room size | `rev.size` | 0–1 | linear | 0.5 | 0.000 | 39.0 | 0 | +0.5 | x |  |

Not analysed (5): `amp.alpha` (amplifier-envelope curvature; not connected to the sound; excluded); `flt.lfo2_depth` (duplicate LFO-2 cutoff depth; not connected to the sound; excluded); `rev.pre_delay` (reverb pre-delay; not connected to the sound; excluded); `cho.rate` (chorus rate; not connected to the sound; excluded); `del.filter` (delay feedback filter; not connected to the sound; excluded).

## Pedalboard (55 parameters)

| S rank | Parameter | Identifier | Range | Mapping | At p = 0.5 | S_i | V rank | V (log-STFT) | gap | inert | mute |
|---:|---|---|---|---|---|---:|---:|---:|---:|:--:|:--:|
| 1.0 | filter mode | `flt.mode` | 5 modes | 5 steps (at 0.2, 0.4, 0.6, 0.8) | HP12 | 1.000 | 1.0 | 877757 | +0.0 |  |  |
| 2.0 | filter cutoff | `flt.cutoff` | 200–8000 Hz | logarithmic | 1265 Hz | 0.420 | 11.0 | 38552.5 | -9.0 |  |  |
| 3.0 | delay time | `del.time` | 0.01–1 s | linear | 0.505 s | 0.370 | 2.0 | 95440 | +1.0 |  |  |
| 4.0 | delay mix | `del.mix` | 0–1 | linear | 0.5 | 0.309 | 3.0 | 82874.7 | +1.0 |  |  |
| 5.0 | master tune | `master.tune` | ±12 st | linear | 0 st | 0.307 | 16.0 | 27076.4 | -11.0 |  |  |
| 6.0 | chorus rate | `cho.rate` | 0.1–10 Hz | linear | 5.05 Hz | 0.296 | 4.0 | 77006.6 | +2.0 |  |  |
| 7.0 | amp env release | `amp.release` | 0–5 s | linear, ≥ 1 ms | 2.5 s | 0.291 | 14.0 | 33979.7 | -7.0 |  |  |
| 8.0 | chorus depth | `cho.depth` | 0–1 | linear | 0.5 | 0.267 | 5.0 | 71939 | +3.0 |  |  |
| 9.0 | chorus centre delay | `cho.centre_delay` | 1–30 ms | linear | 15.5 ms | 0.249 | 6.0 | 67999.2 | +3.0 |  |  |
| 10.0 | amp env sustain | `amp.sustain` | 0–1 | linear | 0.5 | 0.238 | 8.0 | 48518.6 | +2.0 |  |  |
| 11.0 | osc-1 detune (coarse) | `osc1.detune_c` | ±12 st | linear | 0 st | 0.238 | 20.0 | 12060.6 | -9.0 |  |  |
| 12.0 | osc-2 detune (coarse) | `osc2.detune_c` | ±12 st | linear | 0 st | 0.209 | 21.0 | 10767 | -9.0 |  |  |
| 13.0 | osc-1 detune (fine) | `osc1.detune_f` | ±1 st | linear | 0 st | 0.208 | 22.0 | 10583.9 | -9.0 |  |  |
| 14.0 | osc-2 detune (fine) | `osc2.detune_f` | ±1 st | linear | 0 st | 0.195 | 23.0 | 10047.8 | -9.0 |  |  |
| 15.0 | filter resonance | `flt.resonance` | 0–0.9 | linear | 0.45 | 0.186 | 18.0 | 17296.6 | -3.0 |  |  |
| 16.0 | mixer noise level | `mix.noise` | 0–0.5 | linear | 0.25 | 0.182 | 7.0 | 53767 | +9.0 |  |  |
| 17.0 | chorus mix | `cho.mix` | 0–1 | linear | 0.5 | 0.172 | 10.0 | 44461.7 | +7.0 |  |  |
| 18.0 | delay tone filter | `del.filter_hz` | 100–8000 Hz | linear | 4050 Hz | 0.166 | 17.0 | 18982.4 | +1.0 |  |  |
| 19.0 | mod env sustain | `mod.sustain` | 0–1 | linear | 0.5 | 0.166 | 27.0 | 5653.8 | -8.0 |  |  |
| 20.0 | delay feedback | `del.feedback` | 0–0.9 | linear | 0.45 | 0.164 | 15.0 | 27316.6 | +5.0 |  |  |
| 21.0 | osc-1 octave | `osc1.octave` | −2 to +2 oct | 5 steps (rounded at 0.125, 0.375, 0.625, 0.875) | 0 oct | 0.152 | 26.0 | 6857.46 | -5.0 |  |  |
| 22.0 | distortion drive | `dist.drive_db` | 0–40 dB | linear | 20 dB | 0.144 | 12.0 | 37965 | +10.0 |  |  |
| 23.0 | osc-2 octave | `osc2.octave` | −2 to +2 oct | 5 steps (rounded at 0.125, 0.375, 0.625, 0.875) | 0 oct | 0.131 | 28.0 | 5642.14 | -5.0 |  |  |
| 24.0 | master phaser mix | `master.phaser_mix` | 0–0.8 | linear | 0.4 | 0.125 | 25.0 | 8781.62 | -1.0 |  |  |
| 25.0 | distortion tone | `dist.tone` | 500–8000 Hz | linear | 4250 Hz | 0.123 | 24.0 | 9310.96 | +1.0 |  |  |
| 26.0 | amp env curve | `amp.alpha` | 0.1–6 | linear | 3.05 | 0.119 | 13.0 | 37447.5 | +13.0 |  |  |
| 27.5 | filter env depth | `flt.env_depth` | 0–4000 Hz | linear | 2000 Hz | 0.111 | 37.5 | 2872.7 | -10.0 |  |  |
| 27.5 | mod env depth | `mod.depth` | 0–4000 Hz | linear | 2000 Hz | 0.111 | 37.5 | 2872.7 | -10.0 |  |  |
| 29.0 | LFO-1 rate | `lfo1.rate` | 0.1–20 Hz | linear | 10.05 Hz | 0.110 | 29.0 | 5000.91 | +0.0 |  |  |
| 30.0 | osc-2 waveform | `osc2.wave` | 0–1 | linear | 0.5 | 0.110 | 32.0 | 4692.58 | -2.0 |  |  |
| 31.0 | osc-1 waveform | `osc1.wave` | 0–1 | linear | 0.5 | 0.109 | 31.0 | 4730.98 | +0.0 |  |  |
| 32.0 | distortion mix | `dist.mix` | 0–1 | linear | 0.5 | 0.098 | 9.0 | 46677.8 | +23.0 |  |  |
| 33.5 | mixer osc1 | `mix.osc1` | 0–1 | linear | 0.5 | 0.092 | 33.5 | 4206.26 | +0.0 |  |  |
| 33.5 | osc-1 level | `osc1.amplitude` | 0–0.8 | linear | 0.4 | 0.092 | 33.5 | 4206.26 | +0.0 |  |  |
| 35.0 | reverb wet mix | `rev.wet` | 0–0.7 | linear | 0.35 | 0.090 | 19.0 | 12842.9 | +16.0 |  |  |
| 36.0 | LFO-1 waveform | `lfo1.wave` | 4 shapes | 4 steps (at 0.33, 0.66, 0.83) | saw | 0.084 | 30.0 | 4788.62 | +6.0 |  |  |
| 37.0 | mod env release | `mod.release` | 0–5 s | linear, ≥ 1 ms | 2.5 s | 0.084 | 39.0 | 2414.45 | -2.0 |  |  |
| 38.5 | mixer osc2 | `mix.osc2` | 0–1 | linear | 0.5 | 0.081 | 35.5 | 3916.14 | +3.0 |  |  |
| 38.5 | osc-2 level | `osc2.amplitude` | 0–0.8 | linear | 0.4 | 0.081 | 35.5 | 3916.14 | +3.0 |  |  |
| 40.0 | LFO-1 onset delay | `lfo1.delay` | 0–2 s | linear | 1 s | 0.075 | 40.0 | 1998.04 | +0.0 |  |  |
| 41.0 | reverb room size | `rev.room_size` | 0–1 | linear | 0.5 | 0.054 | 41.0 | 1989.93 | +0.0 |  |  |
| 42.0 | LFO-1 pitch depth | `lfo1.pitch_depth` | 0–4 st | linear | 2 st | 0.042 | 46.0 | 359.78 | -4.0 |  |  |
| 43.0 | LFO-1 amp depth | `lfo1.amp_depth` | 0–0.5 | linear | 0.25 | 0.038 | 44.0 | 1426.01 | -1.0 |  |  |
| 44.0 | master volume | `master.volume` | 0.1–1 | linear | 0.55 | 0.022 | 47.0 | 214.7 | -3.0 |  |  |
| 45.0 | amp env attack | `amp.attack` | 0–2 s | linear, ≥ 1 ms | 1 s | 0.022 | 42.0 | 1864.48 | +3.0 |  |  |
| 46.0 | reverb width | `rev.width` | 0–1 | linear | 0.5 | 0.022 | 45.0 | 1025.74 | +1.0 |  |  |
| 47.0 | reverb damping | `rev.damp` | 0–1 | linear | 0.5 | 0.018 | 43.0 | 1833.12 | +4.0 |  |  |
| 48.0 | mod env attack | `mod.attack` | 0–2 s | linear, ≥ 1 ms | 1 s | 0.007 | 48.0 | 52.6955 | +0.0 |  |  |
| 49.0 | LFO-2 rate | `lfo2.rate` | 0.1–20 Hz | linear | 10.05 Hz | 0.005 | 49.0 | 44.291 | +0.0 |  |  |
| 50.0 | LFO-2 onset delay | `lfo2.delay` | 0–2 s | linear | 1 s | 0.002 | 50.0 | 0.393538 | +0.0 |  |  |
| 51.0 | LFO-2 waveform | `lfo2.wave` | 4 shapes | 4 steps (at 0.33, 0.66, 0.83) | saw | 0.001 | 51.0 | 0.352313 | +0.0 |  |  |
| 52.0 | filter LFO-2 depth | `flt.lfo2_depth` | 0–2000 Hz | linear | 1000 Hz | 0.001 | 52.0 | 0.211884 | +0.0 |  |  |
| 54.0 | filter key follow | `flt.key_follow` | 0–1 | linear | 0.5 | 0.000 | 54.0 | 5.8256e-24 | +0.0 | x |  |
| 54.0 | amp env decay | `amp.decay` | 0–2 s | linear, ≥ 1 ms | 1 s | 0.000 | 54.0 | 5.8256e-24 | +0.0 | x |  |
| 54.0 | mod env decay | `mod.decay` | 0–2 s | linear, ≥ 1 ms | 1 s | 0.000 | 54.0 | 5.8256e-24 | +0.0 | x |  |

Not analysed (1): `lfo2.flt_depth` (duplicate LFO-2 cutoff depth; not connected to the sound; excluded).

## Csound (48 parameters)

| S rank | Parameter | Identifier | Range | Mapping | At p = 0.5 | S_i | V rank | V (log-STFT) | gap | inert | mute |
|---:|---|---|---|---|---|---:|---:|---:|---:|:--:|:--:|
| 1.0 | filter type | `flt.type` | LP, HP | 2 steps (HP from 0.5) | HP | 1.000 | 1.0 | 1.5372e+06 | +0.0 |  |  |
| 2.0 | master tune | `master.tune` | ±12 st | linear | 0 st | 0.366 | 11.0 | 27577 | -9.0 |  |  |
| 3.0 | filter cutoff | `flt.cutoff` | 200–8000 Hz | logarithmic | 1265 Hz | 0.365 | 9.0 | 30844.2 | -6.0 |  |  |
| 4.0 | osc-1 detune (coarse) | `osc1.detune_c` | ±12 st | linear | 0 st | 0.273 | 14.0 | 18414.3 | -10.0 |  |  |
| 5.0 | delay mix | `del.mix` | 0–1 | linear | 0.5 | 0.261 | 2.0 | 82358.8 | +3.0 |  |  |
| 6.0 | delay time | `del.time` | 0.01–1 s | linear | 0.505 s | 0.249 | 3.0 | 58619.7 | +3.0 |  |  |
| 7.0 | LFO-1 rate | `lfo1.rate` | 0.1–20 Hz | linear | 10.05 Hz | 0.246 | 12.0 | 23371.3 | -5.0 |  |  |
| 8.0 | amp env attack | `amp.attack` | 0–2 s | linear, ≥ 1 ms | 1 s | 0.224 | 5.0 | 48558.1 | +3.0 |  |  |
| 9.0 | osc-2 detune (coarse) | `osc2.detune_c` | ±12 st | linear | 0 st | 0.214 | 17.0 | 12119.8 | -8.0 |  |  |
| 10.0 | osc-1 detune (fine) | `osc1.detune_f` | ±1 st | linear | 0 st | 0.209 | 15.0 | 14505.2 | -5.0 |  |  |
| 11.0 | LFO-1 pitch depth | `lfo1.pitch_depth` | 0–4 st | linear | 2 st | 0.205 | 16.0 | 14229 | -5.0 |  |  |
| 12.0 | filter env depth | `flt.env_depth` | 0–4000 Hz | linear | 2000 Hz | 0.191 | 21.0 | 9094.26 | -9.0 |  |  |
| 13.0 | osc-1 octave | `osc1.octave` | −2 to +2 oct | 5 steps (rounded at 0.125, 0.375, 0.625, 0.875) | 0 oct | 0.187 | 19.0 | 11360.2 | -6.0 |  |  |
| 14.0 | chorus mix | `cho.mix` | 0–1 | linear | 0.5 | 0.180 | 6.0 | 40556.8 | +8.0 |  |  |
| 15.0 | LFO-2 rate | `lfo2.rate` | 0.1–20 Hz | linear | 10.05 Hz | 0.170 | 24.0 | 6895.16 | -9.0 |  |  |
| 16.0 | mixer noise level | `mix.noise` | 0–0.5 | linear | 0.25 | 0.166 | 10.0 | 29825.1 | +6.0 |  |  |
| 17.0 | osc-2 detune (fine) | `osc2.detune_f` | ±1 st | linear | 0 st | 0.160 | 20.0 | 9099.91 | -3.0 |  |  |
| 18.0 | osc-2 octave | `osc2.octave` | −2 to +2 oct | 5 steps (rounded at 0.125, 0.375, 0.625, 0.875) | 0 oct | 0.145 | 25.0 | 6493.97 | -7.0 |  |  |
| 19.0 | reverb level | `rev.level` | 0–0.7 | linear | 0.35 | 0.144 | 8.0 | 36225.3 | +11.0 |  |  |
| 20.0 | chorus rate | `cho.rate` | 0.1–10 Hz | linear | 5.05 Hz | 0.143 | 4.0 | 52130.5 | +16.0 |  |  |
| 21.0 | mod env attack | `mod.attack` | 0–2 s | linear, ≥ 1 ms | 1 s | 0.117 | 32.0 | 3773.83 | -11.0 |  |  |
| 22.0 | LFO-1 waveform | `lfo1.wave` | 2 shapes | 2 steps (Csound round(); triangle above 0.5) | sine | 0.111 | 23.0 | 7395.91 | -1.0 |  |  |
| 23.0 | reverb time | `rev.time` | 0.1–10 s | linear | 5.05 s | 0.108 | 13.0 | 23124.8 | +10.0 |  |  |
| 24.0 | mod env sustain | `mod.sustain` | 0–1 | linear | 0.5 | 0.106 | 37.0 | 2887.08 | -13.0 |  |  |
| 25.0 | filter LFO-2 depth | `flt.lfo2_depth` | 0–2000 Hz | linear | 1000 Hz | 0.106 | 30.0 | 3888.44 | -5.0 |  |  |
| 26.0 | amp env sustain | `amp.sustain` | 0–1 | linear | 0.5 | 0.096 | 18.0 | 11500.5 | +8.0 |  |  |
| 27.0 | LFO-2 onset delay | `lfo2.delay` | 0–2 s | linear | 1 s | 0.092 | 35.0 | 3351.44 | -8.0 |  |  |
| 28.5 | mixer osc1 | `mix.osc1` | 0–1 | linear | 0.5 | 0.091 | 27.5 | 4994.23 | +1.0 |  |  |
| 28.5 | osc-1 level | `osc1.amplitude` | 0–1 | linear | 0.5 | 0.091 | 27.5 | 4994.23 | +1.0 |  |  |
| 30.0 | distortion drive | `dist.drive` | 0–0.95 | linear | 0.475 | 0.090 | 33.0 | 3413.71 | -3.0 |  |  |
| 31.0 | distortion mix | `dist.mix` | 0–1 | linear | 0.5 | 0.088 | 34.0 | 3402.69 | -3.0 |  |  |
| 32.0 | chorus depth | `cho.depth` | 0–0.08 ms | linear | 0.04 ms | 0.087 | 7.0 | 38617.6 | +25.0 |  |  |
| 33.0 | osc-1 waveform | `osc1.wave` | 0–1 | linear | 0.5 | 0.079 | 29.0 | 4672.47 | +4.0 |  |  |
| 34.0 | distortion tone | `dist.tone` | 500–8000 Hz | linear | 4250 Hz | 0.076 | 41.0 | 1489.18 | -7.0 |  |  |
| 35.5 | osc-2 level | `osc2.amplitude` | 0–1 | linear | 0.5 | 0.072 | 38.5 | 2655.75 | -3.0 |  |  |
| 35.5 | mixer osc2 | `mix.osc2` | 0–1 | linear | 0.5 | 0.072 | 38.5 | 2655.75 | -3.0 |  |  |
| 37.0 | delay feedback | `del.feedback` | 0–0.9 | linear | 0.45 | 0.063 | 22.0 | 7585.01 | +15.0 |  |  |
| 38.0 | mod env decay | `mod.decay` | 0–2 s | linear, ≥ 1 ms | 1 s | 0.062 | 42.0 | 1209.61 | -4.0 |  |  |
| 39.0 | master LFO-3 rate | `master.lfo3_rate` | 0.1–8 Hz | linear | 4.05 Hz | 0.061 | 36.0 | 3131.83 | +3.0 |  |  |
| 40.0 | amp env decay | `amp.decay` | 0–2 s | linear, ≥ 1 ms | 1 s | 0.059 | 31.0 | 3873.21 | +9.0 |  |  |
| 41.0 | LFO-1 amp depth | `lfo1.amp_depth` | 0–0.5 | linear | 0.25 | 0.058 | 26.0 | 5318.02 | +15.0 |  |  |
| 42.0 | osc-2 waveform | `osc2.wave` | 0–1 | linear | 0.5 | 0.050 | 40.0 | 2207.14 | +2.0 |  |  |
| 43.0 | LFO-2 waveform | `lfo2.wave` | 2 shapes | 2 steps (Csound round(); triangle above 0.5) | sine | 0.023 | 43.0 | 265.737 | +0.0 |  |  |
| 44.0 | master volume | `master.volume` | 0.1–1 | linear | 0.55 | 0.000 | 44.0 | 5.6653e-07 | +0.0 |  |  |
| 46.5 | filter resonance | `flt.resonance` | 0–0.89 | linear, capped at 0.89 | 0.45 | 0.000 | 46.5 | 1.75995e-24 | +0.0 | x |  |
| 46.5 | filter key follow | `flt.key_follow` | 0–1 | linear | 0.5 | 0.000 | 46.5 | 1.75995e-24 | +0.0 | x |  |
| 46.5 | amp env release | `amp.release` | 0–5 s | linear, ≥ 1 ms | 2.5 s | 0.000 | 46.5 | 1.75995e-24 | +0.0 | x |  |
| 46.5 | mod env release | `mod.release` | 0–5 s | linear, ≥ 1 ms | 2.5 s | 0.000 | 46.5 | 1.75995e-24 | +0.0 | x |  |

Not analysed (4): `amp.alpha` (amplifier-envelope curvature; not connected to the sound; excluded); `mod.depth` (modulation-envelope depth; not connected to the sound; excluded); `lfo2.flt_depth` (duplicate LFO-2 cutoff depth; not connected to the sound; excluded); `rev.damp` (reverb damping; not connected to the sound; excluded).

## FluidSynth (48 parameters)

| S rank | Parameter | Identifier | Range | Mapping | At p = 0.5 | S_i | V rank | V (log-STFT) | gap | inert | mute |
|---:|---|---|---|---|---|---:|---:|---:|---:|:--:|:--:|
| 1.0 | coarse tune (SF2) | `gen.coarse_tune` | preset ± 120 st | offset (p − 0.5) × 240 st | preset value | 0.923 | 1.0 | 1.07959e+06 | +0.0 |  | x |
| 2.0 | mod-env to pitch (SF2) | `gen.mod_env_pit` | preset ± 12 000 cents (10 oct) | offset (p − 0.5) × 24 000 cents | preset value | 0.905 | 2.0 | 1.07395e+06 | +0.0 |  | x |
| 3.0 | attenuation (SF2) | `gen.attenuation` | preset ± 48 dB | offset (p − 0.5) × 96 dB | preset value | 0.755 | 4.0 | 791758 | -1.0 |  | x |
| 4.0 | mod-LFO to volume (SF2) | `gen.mod_lfo_vol` | preset ± 96 dB | offset (p − 0.5) × 192 dB | preset value | 0.704 | 6.0 | 690994 | -2.0 |  |  |
| 5.0 | mod-env to filter (SF2) | `gen.mod_env_flt` | preset ± 12 000 cents (10 oct) | offset (p − 0.5) × 24 000 cents | preset value | 0.541 | 3.0 | 995910 | +2.0 |  | x |
| 6.0 | expression (CC) | `cc.expression` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.436 | 5.0 | 726955 | +1.0 |  | x |
| 7.0 | mod-LFO to pitch (SF2) | `gen.mod_lfo_pit` | preset ± 12 000 cents (10 oct) | offset (p − 0.5) × 24 000 cents | preset value | 0.389 | 9.0 | 481676 | -2.0 |  |  |
| 8.0 | vib-LFO to pitch (SF2) | `gen.vib_lfo_pit` | preset ± 12 000 cents (10 oct) | offset (p − 0.5) × 24 000 cents | preset value | 0.389 | 8.0 | 481682 | +0.0 |  |  |
| 9.0 | sample start (SF2) | `gen.sample_start` | preset ± 16 383.5 samples | offset (p − 0.5) × 32 767 samples | preset value | 0.248 | 7.0 | 577306 | +2.0 |  | x |
| 10.0 | filter Q (SF2) | `gen.filter_q` | preset ± 48 dB | offset (p − 0.5) × 96 dB | preset value | 0.190 | 10.0 | 326373 | +0.0 |  |  |
| 11.0 | pitch bend | `note.pitch_bend` | ±2 st | linear, 16 384 steps | 0 st | 0.175 | 11.0 | 65135.9 | +0.0 |  |  |
| 12.0 | filter cutoff (SF2) | `gen.filter_fc` | preset ± 6000 cents (5 oct) | offset (p − 0.5) × 12 000 cents | preset value | 0.165 | 12.0 | 56863.5 | +0.0 |  |  |
| 13.0 | vol-env release (SF2) | `gen.vol_release` | preset ± 10 000 timecents (time ×/÷ 323) | offset (p − 0.5) × 20 000 timecents | preset value | 0.150 | 20.0 | 34997.8 | -7.0 |  |  |
| 14.0 | mod-LFO to filter (SF2) | `gen.mod_lfo_flt` | preset ± 12 000 cents (10 oct) | offset (p − 0.5) × 24 000 cents | preset value | 0.141 | 16.0 | 46316.3 | -2.0 |  |  |
| 15.0 | fine tune (SF2) | `gen.fine_tune` | preset ± 99 cents | offset (p − 0.5) × 198 cents | preset value | 0.140 | 13.0 | 56316.2 | +2.0 |  |  |
| 16.0 | pan (CC) | `cc.pan` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.119 | 14.0 | 48823.2 | +2.0 |  |  |
| 17.0 | reverb send (SF2) | `gen.reverb_send` | preset ± 50 % | offset (p − 0.5) × 100 % | preset value | 0.116 | 19.0 | 36942.7 | -2.0 |  |  |
| 18.0 | mod-env decay (SF2) | `gen.mod_decay` | preset ± 10 000 timecents (time ×/÷ 323) | offset (p − 0.5) × 20 000 timecents | preset value | 0.115 | 22.0 | 29686.8 | -4.0 |  |  |
| 19.0 | vib-LFO rate (SF2) | `gen.vib_lfo_freq` | preset ± 10 250 cents (8.54 oct) | offset (p − 0.5) × 20 500 cents | preset value | 0.111 | 17.0 | 38125.2 | +2.0 |  |  |
| 20.0 | stereo balance (CC) | `cc.balance` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.100 | 15.0 | 46358.7 | +5.0 |  |  |
| 21.0 | modulation wheel (CC) | `cc.modulation` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.097 | 18.0 | 37811.4 | +3.0 |  |  |
| 22.0 | reverb send (CC) | `cc.reverb` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.081 | 21.0 | 30057.6 | +1.0 |  |  |
| 23.0 | chorus send (SF2) | `gen.chorus_send` | preset ± 50 % | offset (p − 0.5) × 100 % | preset value | 0.079 | 23.0 | 26986.2 | +0.0 |  |  |
| 24.0 | chorus send (CC) | `cc.chorus` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.060 | 25.0 | 21607.2 | -1.0 |  |  |
| 25.0 | mod-env hold (SF2) | `gen.mod_hold` | preset ± 8500 timecents (time ×/÷ 136) | offset (p − 0.5) × 17 000 timecents | preset value | 0.052 | 27.0 | 16233.5 | -2.0 |  |  |
| 26.0 | vol-env hold (SF2) | `gen.vol_hold` | preset ± 8500 timecents (time ×/÷ 136) | offset (p − 0.5) × 17 000 timecents | preset value | 0.045 | 26.0 | 19078.2 | +0.0 |  |  |
| 27.0 | vib-LFO delay (SF2) | `gen.vib_lfo_dly` | preset ± 8500 timecents (time ×/÷ 136) | offset (p − 0.5) × 17 000 timecents | preset value | 0.039 | 24.0 | 24423 | +3.0 |  |  |
| 28.0 | mod-env release (SF2) | `gen.mod_release` | preset ± 10 000 timecents (time ×/÷ 323) | offset (p − 0.5) × 20 000 timecents | preset value | 0.036 | 30.0 | 7872.26 | -2.0 |  |  |
| 29.0 | vol-env attack (SF2) | `gen.vol_attack` | preset ± 10 000 timecents (time ×/÷ 323) | offset (p − 0.5) × 20 000 timecents | preset value | 0.024 | 28.0 | 11251.4 | +1.0 |  |  |
| 30.0 | mod-env attack (SF2) | `gen.mod_attack` | preset ± 10 000 timecents (time ×/÷ 323) | offset (p − 0.5) × 20 000 timecents | preset value | 0.020 | 29.0 | 10114.8 | +1.0 |  |  |
| 39.5 | vibrato delay (CC) | `cc.vib_delay` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | tremolo (CC) | `cc.tremolo` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | mod-LFO rate (SF2) | `gen.mod_lfo_freq` | preset ± 10 250 cents (8.54 oct) | offset (p − 0.5) × 20 500 cents | preset value | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | mod-LFO delay (SF2) | `gen.mod_lfo_dly` | preset ± 8500 timecents (time ×/÷ 136) | offset (p − 0.5) × 17 000 timecents | preset value | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | vibrato depth (CC) | `cc.vib_depth` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | vibrato rate (CC) | `cc.vib_rate` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | release time (CC) | `cc.release_time` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | resonance (CC) | `cc.resonance` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | brightness (CC) | `cc.brightness` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | breath (CC) | `cc.breath` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | detune (CC) | `cc.detune` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | attack time (CC) | `cc.attack_time` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | portamento (CC) | `cc.portamento` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | phaser (CC) | `cc.phaser` | 0–127 | 128 steps (⌊127 p⌋) | 63 | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | scale tuning (SF2) | `gen.scale_tuning` | preset ± 600 cents per key | offset (p − 0.5) × 1200 cents per key | preset value | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | mod-env sustain (SF2) | `gen.mod_sustain` | preset ± 50 % | offset (p − 0.5) × 100 % | preset value | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | vol-env decay (SF2) | `gen.vol_decay` | preset ± 10 000 timecents (time ×/÷ 323) | offset (p − 0.5) × 20 000 timecents | preset value | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |
| 39.5 | vol-env sustain (SF2) | `gen.vol_sustain` | preset ± 72 dB | offset (p − 0.5) × 144 dB | preset value | 0.000 | 39.5 | 1.25099e-23 | +0.0 | x |  |

Not analysed (2): `note.velocity` (MIDI note velocity; pinned; excluded); `cc.volume` (channel volume, MIDI controller 7; pinned; excluded).

