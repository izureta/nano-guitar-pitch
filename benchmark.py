"""Harmonica (2026), Tables 4–5. Average file-level F1, never pool notes across files."""

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import symusic
import torch
from mir_eval.transcription import match_notes

from corpus import COUNTS, extract, jams, records
from nano_guitar_pitch import Transcriber


def reference(path):
    if path.suffix == ".jams":
        from remi_z import NoteStream

        with tempfile.TemporaryDirectory() as tmp:
            midi = Path(tmp) / "guitar.mid"
            NoteStream.from_triplet_list([list(n) for n in jams(path)]).to_midi(str(midi))
            return reference(midi)
    score = symusic.Score.from_midi(path.read_bytes()).to("second")
    return sorted((n.time, n.time + n.duration, n.pitch) for tr in score.tracks if not tr.is_drum
                  for n in tr.notes if n.duration > 0 and 21 <= n.pitch <= 108)


def metrics(ref, pred):
    est = [(a / 1000, b / 1000, p) for a, b, p in pred]
    frames = int(np.ceil(max((b for _, b, _ in ref + est), default=0) / .025)) + 1

    def encode(notes):
        roll = np.zeros((128, frames), bool)
        intervals = {}
        for a, b, pitch in notes:
            lo, hi = np.ceil(np.array([a, b]) / .025 - .5).astype(int)
            roll[pitch, max(0, lo):hi] = True
            intervals.setdefault(pitch, []).append((a, b))
        return roll, intervals

    r, labels = encode(ref)
    e, guesses = encode(est)

    def f1(hits, total):
        return 2 * hits / total if total else 1.

    def note_f1(offset_ratio):
        hits = 0
        for pitch in labels.keys() & guesses.keys():
            left, right = np.array(labels[pitch]), np.array(guesses[pitch])
            hz = 440 * 2 ** ((pitch - 69) / 12)
            hits += len(match_notes(left, np.full(len(left), hz), right, np.full(len(right), hz),
                                    onset_tolerance=.05, offset_ratio=offset_ratio, offset_min_tolerance=.05))
        return f1(hits, len(ref) + len(est))

    return note_f1(None), note_f1(.2), f1((r & e).sum(), r.sum() + e.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in COUNTS:
        parser.add_argument("--" + name.lower(), type=Path, metavar="DIR")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--csv", type=Path, help="Write per-recording metrics")
    args = parser.parse_args()
    roots = {k: getattr(args, k.lower()) for k in COUNTS if getattr(args, k.lower())}
    if not roots:
        parser.error("Specify at least one of --guitarset, --gaps, --egdb")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = Transcriber(args.weights, args.device)
    rows, means = [], []
    for name, root in roots.items():
        test = records(name, root, "test")
        scores = []
        for wav, label in test:
            pred = model.predict(extract(wav, label))
            scores.append(metrics(reference(label), pred))
            rows.append([name, wav.relative_to(root).as_posix(), *scores[-1]])
        means.extend(np.mean(scores, axis=0))
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf8") as f:
            csv.writer(f).writerows([["Dataset", "File", "OnP", "OnPOff", "Frm"], *rows])
    count = sum(p.numel() for p in model.model.parameters())
    print(" " * 34 + " | ".join(f"{name:^19}" for name in roots))
    print("Model              #Param  xRT  | " + " | ".join("  OnP  OnPOff   Frm" for _ in roots))
    print(f"Nano Guitar Pitch  {count:6}    —  | " + " | ".join(
        f"{a:.3f}   {b:.3f} {c:.3f}" for a, b, c in np.reshape(means, (-1, 3))))


if __name__ == "__main__":
    main()
