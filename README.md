[![Nano Guitar Pitch — Polyphonic guitar transcription. 90.23% GuitarSet OnP F1, 208K parameters, 866 KB checkpoint.](demo/cover.svg)](demo/index.html)

<p align="center">
  <a href="demo/index.html"><strong>Demo</strong></a> ·
  <a href="https://huggingface.co/izureta/nano-guitar-pitch">Hugging Face</a> ·
  <a href="https://pypi.org/project/nano-guitar-pitch/">PyPI</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmark">Benchmark</a> ·
  <a href="#training">Training</a> ·
  <a href="EXPERIMENTS.md">Experiments</a>
</p>

**Turn guitar riffs, chords and solos into editable MIDI or JSON.** Nano Guitar Pitch runs offline on an isolated guitar track. The entire Python pipeline fits in 535 lines, excluding comments and blank lines.

**[Offline player](demo/index.html)** · Click *Download raw file* on GitHub and open the HTML locally. Drop in a track or choose one of three examples. Switch between **MIDI** and **TAB**, then compare the original with a synthesized guitar, clean or through **Iron overdrive**. You can also export text tabs and WAV.

## Install with pip

Python 3.10+ · CPU or CUDA · Model weights included

```sh
pip install nano-guitar-pitch
nano-guitar-pitch guitar.wav
nano-guitar-pitch guitar.wav -o notes.json
```

The CLI writes `guitar.mid` by default. Use `-o` to choose a different path or export JSON.

### Weights

The package includes the 866 KB checkpoint for offline use. [Model card](https://huggingface.co/izureta/nano-guitar-pitch) · [Download weights.pt](https://huggingface.co/izureta/nano-guitar-pitch/resolve/20613e08eb5ffc714a79de5d9f8033f6c95ef3b0/weights.pt)

<details>
<summary><strong>Python API and output</strong></summary>

```python
from nano_guitar_pitch import Transcriber

model = Transcriber()
for note in model.transcribe("guitar.wav"):
    print(note.start_ms, note.end_ms, note.pitch)
```

Reuse the model across files. Each note has a pitch (E2–B6) and start and end times on a 20 ms grid. JSON uses the same fields. The first detected note in *Afterglow* looks like this.

```json
[{"start_ms": 100, "end_ms": 1600, "pitch": 45}]
```

MIDI velocity is fixed at 90. The player estimates fingering in standard tuning. The model cannot identify the original strings, picking dynamics or bends.

</details>

## Architecture

- **[Audio features](nano_guitar_pitch/features.py)** capture magnitude, attack and phase every 20 ms using three window lengths.
- **[The network](nano_guitar_pitch/model.py)** combines eight frequency bands per pitch. Four residual convolutional blocks and cross-pitch attention capture chord and strumming patterns. A bidirectional GRU tracks each of 48 pitches over time.
- **[The decoder](nano_guitar_pitch/__init__.py)** starts a note at an onset peak and ends it when activity drops or the same pitch is played again.

## Benchmark

**90.23% onset-and-pitch F1 on GuitarSet** with 208,003 parameters. Nano scored 0.94 percentage points above the Harmonica XL reproduction with 1/73 of its parameters. YourMT3+ led when note endings also counted.

<table>
<thead>
<tr><th rowspan="2" align="left">Model</th><th rowspan="2">#Param</th><th rowspan="2">xRT</th><th colspan="3">GuitarSet</th><th colspan="3">GAPS</th><th colspan="3">EGDB</th></tr>
<tr><th>OnP</th><th>OnPOff</th><th>Frm</th><th>OnP</th><th>OnPOff</th><th>Frm</th><th>OnP</th><th>OnPOff</th><th>Frm</th></tr>
</thead>
<tbody>
<tr><td><strong>Nano Guitar Pitch</strong></td><td>208K</td><td>—</td><td><strong>.902</strong></td><td>.790</td><td><strong>.900</strong></td><td>.910</td><td>.599</td><td>.759</td><td>.874</td><td>.547</td><td>.748</td></tr>
<tr><td><a href="https://huggingface.co/mimbres/YourMT3">YourMT3+</a></td><td>47.1M</td><td>—</td><td>.894</td><td><strong>.805</strong></td><td>.891</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td><a href="https://github.com/z-huang/harmonica">Harmonica XL</a> · reproduction</td><td>15.1M</td><td>—</td><td>.893</td><td>.766</td><td>.891</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
<tr><td><a href="https://github.com/spotify/basic-pitch">Spotify Basic Pitch</a></td><td>16.7K</td><td>—</td><td>.779</td><td>.552</td><td>.830</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
</tbody>
</table>

One [scoring script](benchmark.py) computed mean per-file F1 for all four models on 120 GuitarSet takes, each recorded by pickup and microphone. Dashes mark unmeasured results.

**OnP** requires the correct pitch and an onset within 50 ms. **OnPOff** adds an end tolerance of 50 ms or 20% of note length, whichever is larger. **Frm** checks active pitches every 25 ms.

All six players appear in both splits. Earlier experiments used some GuitarSet test material. [Checkpoints and confidence intervals](EXPERIMENTS.md#checkpoint-comparison)

## Training

<details>
<summary><strong>Prepare the datasets, run the benchmark and retrain</strong></summary>

We follow [Harmonica (2026), Tables 4–5](https://arxiv.org/pdf/2609.04640#page=8). All scores above come from our own runs. The released checkpoint excludes test recordings from its final fit.

| Dataset | Files to prepare | Train | Test |
|:---|:---|---:|---:|
| [GuitarSet](https://zenodo.org/records/3371780) | Extract `annotation.zip`, `audio_mono-pickup_mix.zip` and `audio_mono-mic.zip` under one root. | 480 | 240 |
| [GAPS v1.1](https://huggingface.co/datasets/xavriley/GAPS) | Keep `gaps_metadata_with_splits.csv`, `audio/` and `midi/` together. | 270 | 30 |
| [EGDB](https://ss12f32v.github.io/Guitar-Transcription/) | Use `audio_label/` and the six `audio_*` WAV directories. | 1,290 | 150 |

GuitarSet uses progressions 1–2 for training and 3 for testing. JAMS labels pass through REMI-z and MIDI. GAPS follows its metadata split. EGDB holds out clips 216–240 across six tones. Each channel or tone counts as a file.

```sh
python -m pip install ".[benchmark]"
python benchmark.py --guitarset data/GuitarSet --gaps data/GAPS --egdb data/EGDB --csv scores.csv
python train.py --guitarset data/GuitarSet --gaps data/GAPS --egdb data/EGDB --output trained.pt
python benchmark.py --guitarset data/GuitarSet --weights trained.pt
```

The benchmark accepts any subset of the three datasets. For external systems, pass decoded `(start_ms, end_ms, midi_pitch)` triples to `metrics(reference(label), predictions)`. Each system kept its own decoder. We used the official YourMT3+ checkpoint, the independent `harmonica-amt 0.3.0` XL implementation and Spotify Basic Pitch `0.4.0` ONNX. **xRT** is inverse real-time factor.

[Training](train.py) uses all 2,040 files and needs about 8 GiB for cached features. Start with a fresh cache if audio changes. The bundled run used seed 521, 2,400 AdamW steps and 12 windows of 2.56 s per batch, balanced across pickup, microphone, GAPS and EGDB. The one-cycle learning rate peaked at 0.003. The table reports CUDA BF16 scores for Nano. CPU FP32 can change borderline predictions.

</details>

<details>
<summary>Demo credits</summary>

*Afterglow* is the clean arpeggio shown above. *Iron lead* is a synthesized solo selected for accurate transcription. *Bossa nova* is `00_BN2-131-B_comp_mix.wav` from the training split of [GuitarSet](https://zenodo.org/records/3371780) by Q. Xi, R. M. Bittner, J. Pauwels, X. Ye and J. P. Bello (2018), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), losslessly encoded as FLAC.

</details>
