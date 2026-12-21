import argparse
import json
from pathlib import Path

import mido
import torch

from . import Transcriber


def save_midi(notes, path):
    # At 120 BPM, 500 ticks per beat gives exactly one millisecond per tick.
    midi = mido.MidiFile(type=0, ticks_per_beat=500)
    track = midi.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=500000))
    events = [(t, velocity, n.pitch) for n in notes for t, velocity in
              ((n.start_ms, 90), (n.end_ms, 0))]
    previous = 0
    for time, velocity, pitch in sorted(events):
        track.append(mido.Message("note_on", note=pitch, velocity=velocity, time=time - previous))
        previous = time
    midi.save(path)


def main():
    parser = argparse.ArgumentParser(description="Transcribe a guitar WAV to MIDI or JSON.")
    parser.add_argument("wav", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="Defaults to a .mid beside the WAV")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    path = args.output or args.wav.with_suffix(".mid")
    if path.suffix.lower() not in (".mid", ".midi", ".json"):
        parser.error("Use .mid, .midi or .json for the output")
    if path.exists():
        parser.error(f"{path} already exists")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Try --device cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        notes = Transcriber(args.weights, args.device).transcribe(args.wav)
        if path.suffix.lower() == ".json":
            path.write_text(json.dumps([n._asdict() for n in notes], indent=2), encoding="utf8")
        else:
            save_midi(notes, path)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{len(notes)} notes → {path}")


if __name__ == "__main__":
    main()
