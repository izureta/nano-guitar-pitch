# Experiment log

[Back to Nano Guitar Pitch](README.md) · [Checkpoint comparison](#checkpoint-comparison) · [Training data and width](#training-data-and-width) · [Architecture search](#architecture-search)

The largest useful change was adding real performances from more recording conditions. Widening the residual blocks gave a much smaller change. The release contains one model, one decoder and the training recipe for that model.

## Checkpoint comparison

All results here come from our runs. The [benchmark](benchmark.py) follows [Harmonica (2026), Tables 4–5](https://arxiv.org/pdf/2609.04640#page=8). The [README](README.md#benchmark) gives the absolute scores. Below, each entry is **Nano Guitar Pitch minus the named model**, in percentage points of F1. Brackets show paired 99% bootstrap intervals, with 4,000 draws over 120 performances and both channels kept together.

| GuitarSet comparison | OnP | OnPOff | Frm |
|:---|---:|---:|---:|
| YourMT3+ | +0.84 [0.31, 1.39] | −1.52 [−2.60, −0.42] | +0.86 [0.39, 1.34] |
| Harmonica XL reproduction | +0.94 [0.46, 1.49] | +2.40 [1.42, 3.41] | +0.86 [0.44, 1.33] |
| Spotify Basic Pitch | +12.36 [10.72, 14.05] | +23.75 [20.81, 26.72] | +6.96 [6.10, 7.90] |

We rescored saved predictions for Nano Guitar Pitch and three external models. The 120 Basic Pitch microphone predictions were generated during this check. Each model kept its own decoder. The dataset, reference conversion, event matching and averaging were identical. A different training corpus or decoder can change these rankings. The intervals quantify variation across takes, with no correction for model selection.

| System | Evaluated implementation | Parameter count convention |
|:---|:---|:---|
| Nano Guitar Pitch | Included checkpoint, seed 521 | 208,003 trainable parameters |
| YourMT3+ | Official YPTF.MoE+Multi noPS weights with local FP32 inference | 47,078,016 model elements, excluding signal-processing constants and running statistics |
| Harmonica XL | Independent harmonica-amt 0.3.0 velocity XL export | 15,136,324 weights across 140 tensors |
| Basic Pitch | 0.4.0 ICASSP 2022 ONNX export | 16,700 weights and biases in six fused neural convolutions, excluding fixed spectral filters |

### Package checks

We checked the 2,040-file training order, all 28,800 window draws for seed 521, initialized tensors, the first loss and one optimizer update against the training implementation. Four real clips produced identical ordered note lists under the same CPU backend. Rescoring the saved checkpoint predictions reproduced all 420 file-level results within 1e−8 percentage points. We did not retrain the network for packaging.

A second run started from WAV files with the packaged CPU FP32 model. Scores below are rounded to six decimal places. The two backends can disagree on notes near a decision threshold.

| Data | Backend | OnP | OnPOff | Frm |
|:---|:---|---:|---:|---:|
| GuitarSet | CUDA BF16 | .902257 | .789909 | .899589 |
| GuitarSet | CPU FP32 | .902330 | .789933 | .899565 |
| GAPS | CUDA BF16 | .910242 | .598951 | .759354 |
| GAPS | CPU FP32 | .910237 | .598990 | .759602 |
| EGDB | CUDA BF16 | .873847 | .546868 | .748145 |
| EGDB | CPU FP32 | .874015 | .546252 | .748193 |

## Training data and width

We held the decoder, number of updates, window length, batch size and seed pair fixed. First we replaced pickup-only training with equal shares of GuitarSet pickup, GuitarSet mic, GAPS and EGDB. Then we changed only the internal channel count of four residual blocks. Every fit used 2,400 updates of 12 windows, each 128 frames long.

Here the metric is **mean file-level OnP in percent**, averaged across two separately scored training runs (521 and 522). The README describes the first scheduled run. No predictions were averaged at inference.

| Training condition | Parameters | GuitarSet | GAPS | EGDB |
|:---|---:|---:|---:|---:|
| Pickup only | 208,003 | 89.626 | 82.905 | 80.270 |
| Four sources · 48 | 208,003 | 90.181 | 90.988 | 87.094 |
| Four sources · 144 | 393,091 | 90.230 | 91.187 | 86.929 |
| Four sources · 288 | 670,723 | 90.273 | 91.221 | 86.680 |

Paired changes in percentage points, with 99% intervals. We resampled complete takes, keeping the two channels of each GuitarSet take and the six tones of each EGDB take together.

| Change | GuitarSet | GAPS | EGDB |
|:---|---:|---:|---:|
| Data mix | +0.554 [+0.239, +0.893] | +8.083 [+6.785, +9.491] | +6.824 [+4.381, +9.182] |
| 144 vs 48 | +0.049 [-0.109, +0.206] | +0.199 [-0.049, +0.440] | -0.164 [-0.709, +0.342] |
| 288 vs 48 | +0.092 [-0.068, +0.252] | +0.232 [+0.046, +0.432] | -0.414 [-1.225, +0.276] |

- **Data.** GuitarSet microphone OnP gained 1.70 points. Pickup lost 0.59 and overall OnPOff lost 0.47. The experiment measures the whole change in training mix. It cannot assign the gain to a single added dataset.
- **Width.** Tripling the total parameter count produced +0.09 points on GuitarSet, with the interval spanning zero. EGDB moved in the opposite direction. We kept width 48. This test says little about scaling other parts of the architecture or increasing training time.
- **Independence.** The final training split excluded test files. Earlier architecture development reused some GuitarSet progression 3 performances. Guitarists also overlap between the train and test splits. These are repeat evaluations, and the small number of players limits generalization claims.

## Architecture search

The exploratory validation set was **60 pickup recordings by GuitarSet player 04, with 10,253 notes**. These tables use pooled note F1 for pitch and onset within 50 ms. The README averages file scores. Keep the two protocols separate.

The 135,619-parameter control scored **86.3554%**. We refit each variant with the same two seeds and window orders, 2,400 updates per fit and a fixed onset threshold of 0.45. We required an average improvement of at least 0.20 percentage points, positive effects on both runs and a positive lower bound of the paired 99% interval. There were **43 positive means, 21 improvements on both runs and 3 passes** among the 60 individual changes.

### Combining changes

We ranked changes by mean validation gain and tested five combinations. **T** supplied the architecture for the later multi-dataset training runs. Its ten isolated gains summed to 3.114 points, but the measured gain together was 0.794. **M** had the largest mean on this validation set. Its result does not establish how it would perform with the final training mix.

| Group | Ranks | F1 (%) | Sum of individual Δ | Measured Δ | 99% interval |
|:---|:---|---:|---:|---:|---:|
| T | 1–10 | 87.149 | +3.114 | +0.794 | [+0.305, +1.397] |
| M | 11–33 | 87.206 | +2.860 | +0.851 | [+0.319, +1.614] |
| S | 34–43 | 86.447 | +0.388 | +0.092 | [-0.419, +0.629] |
| TS | 1–10 and 34–43 | 87.040 | +3.502 | +0.685 | [+0.069, +1.512] |
| TMS | 1–43 (invalid) | 78.425 | +6.363 | -7.930 | [-9.472, -6.320] |

**Invalid run.** In TMS, 06.E and 08.D both replaced the same timing penalty. Combining them subtracted it twice and led to negative losses. We retain the observed regression for traceability. It cannot quantify the effect of combining all 43 changes correctly.

Across all 125 comparisons, a simultaneous bootstrap check left only T above zero at 95% and none at 99%. The following individual intervals describe each comparison separately. All deltas are percentage points.

<details>
<summary><strong>60 individual changes, ranked by mean gain</strong></summary>

The first two digits give the round. The letter identifies the change within that round. The seed columns show separate runs. Pass refers to the validation rule above.

| Rank | ID | Change | Δ | 521 | 522 | 99% interval | Pass |
|---:|:---|:---|---:|---:|---:|---:|:---:|
| 1 | 06.A | Strum direction | +0.399 | +0.582 | +0.216 | [+0.040, +0.797] | yes |
| 2 | 04.A | Shared attack modulation | +0.368 | +0.573 | +0.162 | [-0.028, +0.815] | · |
| 3 | 05.A | Global rhythm GRU | +0.352 | +0.639 | +0.065 | [-0.118, +0.858] | · |
| 4 | 12.A | Learned inter-voice lag | +0.320 | +0.435 | +0.205 | [+0.061, +0.595] | yes |
| 5 | 08.A | Relative chord intervals | +0.319 | +0.543 | +0.095 | [-0.026, +0.709] | · |
| 6 | 11.A | Cross-pitch attention | +0.310 | +0.646 | -0.026 | [-0.082, +0.716] | · |
| 7 | 02.B | Shared onset context | +0.308 | +0.432 | +0.184 | [-0.068, +0.687] | · |
| 8 | 06.E | Onset timing uncertainty | +0.278 | +0.347 | +0.210 | [+0.020, +0.500] | yes |
| 9 | 10.E | Harmonic group dropout | +0.240 | +0.269 | +0.212 | [-0.127, +0.603] | · |
| 10 | 03.A | Low versus high pitch context | +0.221 | +0.221 | +0.221 | [-0.142, +0.621] | · |
| 11 | 07.A | Learned pitch weights | +0.215 | +0.520 | -0.090 | [-0.157, +0.588] | · |
| 12 | 01.E | Repeat penalty on held notes | +0.177 | +0.227 | +0.128 | [-0.067, +0.435] | · |
| 13 | 04.C | Repeated chord detection | +0.176 | +0.334 | +0.019 | [-0.066, +0.417] | · |
| 14 | 08.B | Link partials to their sources | +0.173 | +0.299 | +0.048 | [-0.176, +0.586] | · |
| 15 | 08.D | Shared chord timing shift | +0.165 | +0.272 | +0.057 | [-0.087, +0.421] | · |
| 16 | 11.E | Loss near onset threshold | +0.163 | +0.206 | +0.121 | [-0.121, +0.437] | · |
| 17 | 10.A | Pitch statistics in the residual trunk | +0.154 | +0.424 | -0.117 | [-0.227, +0.654] | · |
| 18 | 06.B | Magnitude against recent history | +0.151 | +0.323 | -0.022 | [-0.082, +0.381] | · |
| 19 | 11.D | Frequency response augmentation | +0.135 | +0.276 | -0.005 | [-0.105, +0.360] | · |
| 20 | 05.C | Competition for partials | +0.129 | +0.206 | +0.051 | [+0.025, +0.238] | · |
| 21 | 01.D | Adjacent semitone separation | +0.115 | +0.150 | +0.080 | [-0.087, +0.316] | · |
| 22 | 02.C | Phase consistency across windows | +0.112 | +0.210 | +0.013 | [-0.040, +0.290] | · |
| 23 | 05.B | Complex spectral change | +0.109 | +0.290 | -0.071 | [-0.202, +0.398] | · |
| 24 | 05.E | Sum of positive slopes | +0.108 | +0.244 | -0.028 | [-0.135, +0.346] | · |
| 25 | 12.D | Onset mass per pitch | +0.103 | +0.268 | -0.063 | [-0.128, +0.300] | · |
| 26 | 08.E | Local peak training | +0.101 | +0.192 | +0.009 | [-0.200, +0.380] | · |
| 27 | 09.C | Neighbor context after recurrence | +0.096 | +0.322 | -0.129 | [-0.200, +0.344] | · |
| 28 | 03.E | Couple onset, activity and offset | +0.094 | +0.340 | -0.152 | [-0.075, +0.276] | · |
| 29 | 12.B | Odd partials one octave below | +0.085 | +0.253 | -0.084 | [-0.265, +0.423] | · |
| 30 | 06.C | Pairwise partial interactions | +0.080 | +0.270 | -0.110 | [-0.161, +0.276] | · |
| 31 | 09.A | Recurrence along pitch | +0.079 | +0.010 | +0.148 | [-0.220, +0.348] | · |
| 32 | 04.E | Brier loss | +0.072 | +0.234 | -0.091 | [-0.178, +0.346] | · |
| 33 | 11.B | Third-semitone grid | +0.069 | +0.162 | -0.024 | [-0.074, +0.225] | · |
| 34 | 07.B | Neighbor-aware spectral flux | +0.067 | +0.128 | +0.006 | [-0.065, +0.225] | · |
| 35 | 10.B | Octave-spaced convolution | +0.061 | +0.167 | -0.044 | [-0.329, +0.418] | · |
| 36 | 12.C | Previous activity correction | +0.053 | +0.208 | -0.102 | [-0.239, +0.317] | · |
| 37 | 07.E | Chord pitch distribution | +0.050 | +0.200 | -0.100 | [-0.202, +0.305] | · |
| 38 | 06.D | Same-pitch peak matching | +0.046 | +0.210 | -0.119 | [-0.164, +0.259] | · |
| 39 | 01.B | 40 ms feature difference | +0.035 | +0.208 | -0.139 | [-0.172, +0.247] | · |
| 40 | 01.C | Octave pair product | +0.026 | +0.210 | -0.158 | [-0.287, +0.318] | · |
| 41 | 08.C | Shared harmonic detuning | +0.025 | +0.047 | +0.004 | [-0.152, +0.213] | · |
| 42 | 02.A | Adaptive harmonic weights | +0.021 | -0.033 | +0.074 | [-0.303, +0.316] | · |
| 43 | 09.B | Bandwise temporal processing | +0.004 | +0.040 | -0.032 | [-0.257, +0.251] | · |
| 44 | 02.E | Dice loss on onset peaks | -0.001 | +0.200 | -0.201 | [-0.338, +0.341] | · |
| 45 | 11.C | Harmonic envelope correlation | -0.008 | +0.051 | -0.067 | [-0.184, +0.166] | · |
| 46 | 04.B | Octave phase relation | -0.010 | -0.186 | +0.167 | [-0.214, +0.202] | · |
| 47 | 01.A | Absolute frequency coordinate | -0.039 | +0.074 | -0.151 | [-0.259, +0.166] | · |
| 48 | 09.D | Channel statistic mixing | -0.052 | +0.049 | -0.153 | [-0.361, +0.222] | · |
| 49 | 03.B | Local spectral contrast | -0.067 | +0.062 | -0.196 | [-0.277, +0.171] | · |
| 50 | 02.D | Per-string transition classes | -0.068 | +0.078 | -0.213 | [-0.287, +0.137] | · |
| 51 | 10.D | Per-channel normalization | -0.070 | -0.107 | -0.032 | [-0.382, +0.213] | · |
| 52 | 09.E | Short-note weighting | -0.077 | +0.049 | -0.203 | [-0.246, +0.119] | · |
| 53 | 07.D | Chord onset distribution | -0.082 | -0.133 | -0.031 | [-0.365, +0.223] | · |
| 54 | 03.C | Separate onset memory | -0.090 | +0.195 | -0.374 | [-0.345, +0.143] | · |
| 55 | 03.D | Onset count error | -0.094 | +0.132 | -0.321 | [-0.371, +0.205] | · |
| 56 | 04.D | Intermediate onset head | -0.193 | -0.068 | -0.318 | [-0.553, +0.141] | · |
| 57 | 10.C | LSTM in place of GRU | -0.204 | -0.199 | -0.209 | [-0.515, +0.116] | · |
| 58 | 05.D | Per-string activity | -0.222 | -0.146 | -0.298 | [-0.421, -0.020] | · |
| 59 | 07.C | Skip connection to onset logit | -0.385 | -0.138 | -0.632 | [-0.682, -0.082] | · |
| 60 | 12.E | Gradient conflict mitigation | -1.398 | -1.020 | -1.776 | [-2.058, -0.750] | · |

</details>

<details>
<summary><strong>60 within-round combinations</strong></summary>

Each round covered the full combinations of A, B and C in one group and D and E in a second group. For example, 06.AB combines 06.A and 06.B. Cells give the measured change against the same control.

| Round | AB | AC | BC | ABC | DE |
|:---|---:|---:|---:|---:|---:|
| 01 | -0.013 | +0.099 | +0.087 | +0.050 | +0.136 |
| 02 | +0.201 | +0.069 | +0.252 | +0.299 | +0.147 |
| 03 | +0.210 | +0.277 | -0.029 | +0.292 | +0.055 |
| 04 | +0.225 | +0.254 | +0.257 | +0.220 | -0.099 |
| 05 | +0.467 | +0.443 | +0.186 | +0.527 | -0.083 |
| 06 | +0.295 | +0.377 | +0.081 | +0.293 | +0.279 |
| 07 | +0.237 | -0.439 | -0.292 | -0.400 | +0.015 |
| 08 | +0.352 | +0.237 | +0.182 | +0.332 | +0.221 |
| 09 | +0.068 | +0.293 | +0.200 | +0.078 | -0.002 |
| 10 | +0.353 | +0.176 | +0.067 | +0.431 | +0.008 |
| 11 | +0.402 | +0.439 | -0.042 | +0.357 | +0.205 |
| 12 | +0.353 | -0.021 | +0.174 | +0.010 | -1.287 |

</details>

## Earlier directions

- **Synthetic guitar.** We started with isolated notes and chords, then moved to performances with overlapping notes, repeated attacks, gain changes and several amplifier responses. The Legacy amplifier was reserved for transfer checks. Synthetic success did not predict the errors on real players.
- **Acoustic features.** We tried harmonic evidence, onset and activity heads, tuning shifts, temporal context, string supervision and decoder thresholds. The shipped model keeps multi-resolution magnitude and phase features, contextual pitch interactions and a recurrent path per pitch.
- **Accompaniment.** Synthetic interference, denoising, distillation and two-input models produced mixed results. Some improvements on mixtures came with extra piano notes. The supported input remains one guitar track.
- **Musical context.** We tested MusicBERT rescoring and phrase prediction. A plausible next note could still be absent from the recording. Neither approach earned a place in the final decoder.
- **External models.** We compared PT, S6, Harkn, Basic Pitch, YourMT3+ and an independent Harmonica XL implementation on earlier subsets. We also removed components from the larger models and tried transferring ideas into the small network. Only systems with a complete paired GuitarSet evaluation appear in the README.
- **Annotation checks.** We inspected timing, duplicates and quiet chord tones. The benchmark preserves the original labels. We did not retime references to make a prediction match.

The tables cover the 12-round search, the five cross-round combinations and the completed data and width comparisons. Earlier exploratory work is summarized by topic. Only the final training and evaluation code is distributed.
