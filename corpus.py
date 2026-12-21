"""Shared public data splits and audio preprocessing for training and evaluation."""

import csv
import json
from pathlib import Path

from scipy.io import wavfile
from scipy.signal import resample_poly

from nano_guitar_pitch.features import features

TONES = ("DI", "Marshall", "Ftwin", "Mesa", "Plexi", "JCjazz")
COUNTS = {"GuitarSet": (480, 240), "GAPS": (270, 30), "EGDB": (1290, 150)}


def records(name, root, split):
    root = Path(root)
    test = split == "test"
    if name == "GuitarSet":
        labels = sorted(p for p in root.rglob("*.jams") if not p.name.startswith("."))
        labels = [p for p in labels if (p.stem.split("_")[1].split("-")[0][-1] == "3") == test]
        audio = {p.name: p for p in root.rglob("*.wav") if not p.name.startswith(".")}
        pairs = [(audio[f"{p.stem}_{suffix}.wav"], p) for suffix in ("mix", "mic") for p in labels]
    elif name == "GAPS":
        with (root / "gaps_metadata_with_splits.csv").open(encoding="utf-8-sig", newline="") as f:
            pairs = [(root / r["audio_path"], root / r["midi_path"])
                     for r in csv.DictReader(f) if r["split"] == split]
    else:
        prefix = "audio_" if (root / "audio_DI").is_dir() else ""
        numbers = range(216, 241) if test else range(1, 216)
        pairs = [(root / f"{prefix}{tone}/{i}.wav", root / f"{prefix}label/{i}.midi")
                 for i in numbers for tone in TONES]
    expected = COUNTS[name][test]
    if len(pairs) != expected or len({wav for wav, _ in pairs}) != expected:
        raise ValueError(f"Expected {expected} distinct {name} {split} recordings in {root}")
    for wav, label in pairs:
        for path in (wav, label):
            if not path.is_file():
                raise FileNotFoundError(path)
    return pairs


def jams(path):
    for track in json.loads(path.read_text(encoding="utf-8"))["annotations"]:
        if track["namespace"] == "note_midi":
            for event in track["data"]:
                start = event["time"]
                yield start, start + event["duration"], round(event["value"])


def extract(wav, label):
    rate, x = wavfile.read(wav)
    if label.suffix == ".jams":
        x = x.astype("f") / (2 ** (8 * x.dtype.itemsize - 1))
        x = resample_poly(x, 48000, rate)
        # Player 05 pickup was originally level-matched before peak normalization.
        if wav.name.startswith("05_") and wav.name.endswith("_mix.wav"):
            x = x * .041 / (x.std() + 1e-8)
        x = (x * (.92 / max(abs(x).max(), 1e-7))).astype("f")
        rate = 48000
    return features(rate, x)
