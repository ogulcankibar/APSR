# Top-15 parameters per backend

Two lists per backend: the highest Sweep Test scores $S_i$, and the highest Variance Test scores $V_i$ (log-STFT map, $K = 128$). `Identifier` is the exact parameter name used by the backend wrapper and by every result CSV and audio folder; `Parameter` is its readable form. Ranks are average ranks, so tied parameters share a fractional rank.


## TorchSynth

### by Sweep Test $S_i$

| Rank | Parameter | Identifier | $S_i$ |
|---:|---|---|---:|
| 1.0 | osc-2 tuning | `vco2.tuning` | 0.876 |
| 2.0 | osc-2 mod depth | `vco2.mod_depth` | 0.794 |
| 3.5 | env-1 release | `adsr1.release` | 0.635 |
| 3.5 | env-2 release | `adsr2.release` | 0.635 |
| 5.5 | LFO-1 level env release | `lfo1_amp.release` | 0.501 |
| 5.5 | LFO-2 level env release | `lfo2_amp.release` | 0.501 |
| 7.0 | osc-2 initial phase | `vco2.initial_phase` | 0.437 |
| 8.0 | osc-1 initial phase | `vco1.initial_phase` | 0.420 |
| 9.0 | osc-1 tuning | `vco1.tuning` | 0.377 |
| 10.0 | osc-1 mod depth | `vco1.mod_depth` | 0.361 |
| 11.0 | mixer osc-2 level | `mixer.vco2` | 0.314 |
| 12.0 | mixer noise level | `mixer.noise` | 0.275 |
| 13.0 | mixer osc-1 level | `mixer.vco1` | 0.193 |
| 14.5 | mod: env-1 → osc-1 amp | `mm.adsr1_vco1a` | 0.134 |
| 14.5 | mod: env-2 → osc-1 amp | `mm.adsr2_vco1a` | 0.134 |

### by Variance Test $V_i$

| Rank | Parameter | Identifier | $V_i$ |
|---:|---|---|---:|
| 1.0 | osc-2 tuning | `vco2.tuning` | 723,260 |
| 2.0 | osc-2 mod depth | `vco2.mod_depth` | 604,826 |
| 3.0 | mixer noise level | `mixer.noise` | 216,574 |
| 4.5 | env-1 release | `adsr1.release` | 199,934 |
| 4.5 | env-2 release | `adsr2.release` | 199,934 |
| 6.5 | LFO-1 level env release | `lfo1_amp.release` | 145,313 |
| 6.5 | LFO-2 level env release | `lfo2_amp.release` | 145,313 |
| 8.0 | mixer osc-2 level | `mixer.vco2` | 71,261 |
| 9.0 | osc-2 shape | `vco2.shape` | 31,878 |
| 10.5 | env-2 attack | `adsr2.attack` | 30,489 |
| 10.5 | env-1 attack | `adsr1.attack` | 30,489 |
| 12.0 | osc-2 initial phase | `vco2.initial_phase` | 28,433 |
| 13.0 | osc-1 tuning | `vco1.tuning` | 21,103 |
| 14.0 | osc-1 initial phase | `vco1.initial_phase` | 19,537 |
| 15.0 | osc-1 mod depth | `vco1.mod_depth` | 16,995 |

## Pyo

### by Sweep Test $S_i$

| Rank | Parameter | Identifier | $S_i$ |
|---:|---|---|---:|
| 1.0 | amp env release | `amp.release` | 0.954 |
| 2.0 | filter type | `flt.type` | 0.600 |
| 3.0 | filter resonance | `flt.resonance` | 0.431 |
| 4.0 | delay mix | `del.mix` | 0.286 |
| 5.0 | delay time | `del.time` | 0.223 |
| 6.0 | distortion mix | `dist.mix` | 0.035 |
| 7.0 | master volume | `master.volume` | 0.031 |
| 8.0 | filter cutoff | `flt.cutoff` | 0.026 |
| 9.0 | amp env attack | `amp.attack` | 0.025 |
| 10.0 | mod env attack | `mod.attack` | 0.019 |
| 11.0 | mixer noise level | `mix.noise` | 0.016 |
| 12.0 | filter env depth | `flt.env_depth` | 0.013 |
| 13.0 | mod env depth | `mod.depth` | 0.012 |
| 14.0 | osc-2 detune (coarse) | `osc2.detune_c` | 0.011 |
| 15.0 | osc-1 detune (fine) | `osc1.detune_f` | 0.009 |

### by Variance Test $V_i$

| Rank | Parameter | Identifier | $V_i$ |
|---:|---|---|---:|
| 1.0 | filter type | `flt.type` | 1,528,710 |
| 2.0 | amp env release | `amp.release` | 1,244,680 |
| 3.0 | filter resonance | `flt.resonance` | 292,583 |
| 4.0 | delay mix | `del.mix` | 145,461 |
| 5.0 | master volume | `master.volume` | 75,207 |
| 6.0 | amp env attack | `amp.attack` | 55,156 |
| 7.0 | distortion mix | `dist.mix` | 52,992 |
| 8.0 | filter cutoff | `flt.cutoff` | 34,284 |
| 9.0 | mixer noise level | `mix.noise` | 25,500 |
| 10.0 | mod env attack | `mod.attack` | 23,818 |
| 11.0 | filter env depth | `flt.env_depth` | 20,402 |
| 12.0 | mod env depth | `mod.depth` | 18,996 |
| 13.0 | master tune | `master.tune` | 12,969 |
| 14.0 | osc-1 detune (coarse) | `osc1.detune_c` | 5,688 |
| 15.0 | osc-2 detune (coarse) | `osc2.detune_c` | 4,684 |

## Pedalboard

### by Sweep Test $S_i$

| Rank | Parameter | Identifier | $S_i$ |
|---:|---|---|---:|
| 1.0 | filter mode | `flt.mode` | 1.000 |
| 2.0 | filter cutoff | `flt.cutoff` | 0.420 |
| 3.0 | delay time | `del.time` | 0.370 |
| 4.0 | delay mix | `del.mix` | 0.309 |
| 5.0 | master tune | `master.tune` | 0.307 |
| 6.0 | chorus rate | `cho.rate` | 0.296 |
| 7.0 | amp env release | `amp.release` | 0.291 |
| 8.0 | chorus depth | `cho.depth` | 0.267 |
| 9.0 | chorus centre delay | `cho.centre_delay` | 0.249 |
| 10.0 | amp env sustain | `amp.sustain` | 0.238 |
| 11.0 | osc-1 detune (coarse) | `osc1.detune_c` | 0.238 |
| 12.0 | osc-2 detune (coarse) | `osc2.detune_c` | 0.209 |
| 13.0 | osc-1 detune (fine) | `osc1.detune_f` | 0.208 |
| 14.0 | osc-2 detune (fine) | `osc2.detune_f` | 0.195 |
| 15.0 | filter resonance | `flt.resonance` | 0.186 |

### by Variance Test $V_i$

| Rank | Parameter | Identifier | $V_i$ |
|---:|---|---|---:|
| 1.0 | filter mode | `flt.mode` | 877,757 |
| 2.0 | delay time | `del.time` | 95,440 |
| 3.0 | delay mix | `del.mix` | 82,875 |
| 4.0 | chorus rate | `cho.rate` | 77,007 |
| 5.0 | chorus depth | `cho.depth` | 71,939 |
| 6.0 | chorus centre delay | `cho.centre_delay` | 67,999 |
| 7.0 | mixer noise level | `mix.noise` | 53,767 |
| 8.0 | amp env sustain | `amp.sustain` | 48,519 |
| 9.0 | distortion mix | `dist.mix` | 46,678 |
| 10.0 | chorus mix | `cho.mix` | 44,462 |
| 11.0 | filter cutoff | `flt.cutoff` | 38,552 |
| 12.0 | distortion drive | `dist.drive_db` | 37,965 |
| 13.0 | amp env curve | `amp.alpha` | 37,448 |
| 14.0 | amp env release | `amp.release` | 33,980 |
| 15.0 | delay feedback | `del.feedback` | 27,317 |

## Csound

### by Sweep Test $S_i$

| Rank | Parameter | Identifier | $S_i$ |
|---:|---|---|---:|
| 1.0 | filter type | `flt.type` | 1.000 |
| 2.0 | master tune | `master.tune` | 0.366 |
| 3.0 | filter cutoff | `flt.cutoff` | 0.365 |
| 4.0 | osc-1 detune (coarse) | `osc1.detune_c` | 0.273 |
| 5.0 | delay mix | `del.mix` | 0.261 |
| 6.0 | delay time | `del.time` | 0.249 |
| 7.0 | LFO-1 rate | `lfo1.rate` | 0.246 |
| 8.0 | amp env attack | `amp.attack` | 0.224 |
| 9.0 | osc-2 detune (coarse) | `osc2.detune_c` | 0.214 |
| 10.0 | osc-1 detune (fine) | `osc1.detune_f` | 0.209 |
| 11.0 | LFO-1 pitch depth | `lfo1.pitch_depth` | 0.205 |
| 12.0 | filter env depth | `flt.env_depth` | 0.191 |
| 13.0 | osc-1 octave | `osc1.octave` | 0.187 |
| 14.0 | chorus mix | `cho.mix` | 0.180 |
| 15.0 | LFO-2 rate | `lfo2.rate` | 0.170 |

### by Variance Test $V_i$

| Rank | Parameter | Identifier | $V_i$ |
|---:|---|---|---:|
| 1.0 | filter type | `flt.type` | 1,537,200 |
| 2.0 | delay mix | `del.mix` | 82,359 |
| 3.0 | delay time | `del.time` | 58,620 |
| 4.0 | chorus rate | `cho.rate` | 52,130 |
| 5.0 | amp env attack | `amp.attack` | 48,558 |
| 6.0 | chorus mix | `cho.mix` | 40,557 |
| 7.0 | chorus depth | `cho.depth` | 38,618 |
| 8.0 | reverb level | `rev.level` | 36,225 |
| 9.0 | filter cutoff | `flt.cutoff` | 30,844 |
| 10.0 | mixer noise level | `mix.noise` | 29,825 |
| 11.0 | master tune | `master.tune` | 27,577 |
| 12.0 | LFO-1 rate | `lfo1.rate` | 23,371 |
| 13.0 | reverb time | `rev.time` | 23,125 |
| 14.0 | osc-1 detune (coarse) | `osc1.detune_c` | 18,414 |
| 15.0 | osc-1 detune (fine) | `osc1.detune_f` | 14,505 |

## FluidSynth

### by Sweep Test $S_i$

| Rank | Parameter | Identifier | $S_i$ |
|---:|---|---|---:|
| 1.0 | coarse tune (SF2) | `gen.coarse_tune` | 0.923 |
| 2.0 | mod-env to pitch (SF2) | `gen.mod_env_pit` | 0.905 |
| 3.0 | attenuation (SF2) | `gen.attenuation` | 0.755 |
| 4.0 | mod-LFO to volume (SF2) | `gen.mod_lfo_vol` | 0.704 |
| 5.0 | mod-env to filter (SF2) | `gen.mod_env_flt` | 0.541 |
| 6.0 | expression (CC) | `cc.expression` | 0.436 |
| 7.0 | mod-LFO to pitch (SF2) | `gen.mod_lfo_pit` | 0.389 |
| 8.0 | vib-LFO to pitch (SF2) | `gen.vib_lfo_pit` | 0.389 |
| 9.0 | sample start (SF2) | `gen.sample_start` | 0.248 |
| 10.0 | filter Q (SF2) | `gen.filter_q` | 0.190 |
| 11.0 | pitch bend | `note.pitch_bend` | 0.175 |
| 12.0 | filter cutoff (SF2) | `gen.filter_fc` | 0.165 |
| 13.0 | vol-env release (SF2) | `gen.vol_release` | 0.150 |
| 14.0 | mod-LFO to filter (SF2) | `gen.mod_lfo_flt` | 0.141 |
| 15.0 | fine tune (SF2) | `gen.fine_tune` | 0.140 |

### by Variance Test $V_i$

| Rank | Parameter | Identifier | $V_i$ |
|---:|---|---|---:|
| 1.0 | coarse tune (SF2) | `gen.coarse_tune` | 1,079,590 |
| 2.0 | mod-env to pitch (SF2) | `gen.mod_env_pit` | 1,073,950 |
| 3.0 | mod-env to filter (SF2) | `gen.mod_env_flt` | 995,910 |
| 4.0 | attenuation (SF2) | `gen.attenuation` | 791,758 |
| 5.0 | expression (CC) | `cc.expression` | 726,955 |
| 6.0 | mod-LFO to volume (SF2) | `gen.mod_lfo_vol` | 690,994 |
| 7.0 | sample start (SF2) | `gen.sample_start` | 577,306 |
| 8.0 | vib-LFO to pitch (SF2) | `gen.vib_lfo_pit` | 481,682 |
| 9.0 | mod-LFO to pitch (SF2) | `gen.mod_lfo_pit` | 481,676 |
| 10.0 | filter Q (SF2) | `gen.filter_q` | 326,373 |
| 11.0 | pitch bend | `note.pitch_bend` | 65,136 |
| 12.0 | filter cutoff (SF2) | `gen.filter_fc` | 56,864 |
| 13.0 | fine tune (SF2) | `gen.fine_tune` | 56,316 |
| 14.0 | pan (CC) | `cc.pan` | 48,823 |
| 15.0 | stereo balance (CC) | `cc.balance` | 46,359 |
