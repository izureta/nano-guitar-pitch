"""Train the 208,003-parameter checkpoint from the three public training splits."""

import argparse
import math
from collections import defaultdict, deque
from pathlib import Path

import mido
import numpy as np
import torch
from torch.nn import functional as F

from corpus import COUNTS, extract, jams, records
from nano_guitar_pitch import NanoGuitarPitch

STEPS, BATCH, FRAMES = 2400, 12, 128
PER_SOURCE = STEPS * BATCH // 4


def midi_notes(path):
    held = defaultdict(deque)
    time = 0.
    for event in mido.MidiFile(path):
        time += event.time
        if event.type not in ("note_on", "note_off"):
            continue
        queue = held[event.channel, event.note]
        if event.type == "note_on" and event.velocity:
            queue.append(time)
        elif queue:
            start = queue.popleft()
            if time > start:
                yield start, time, event.note


def targets(frames, path):
    notes = jams(path) if path.suffix == ".jams" else midi_notes(path)
    y = np.zeros((frames, 56, 3), "f")
    for start, end, pitch in notes:
        if not 36 <= pitch < 92:
            continue
        p = pitch - 36
        a, b = round(1000 * start), round(1000 * end)
        if path.suffix == ".jams" and b <= a:
            continue
        b = max(b, a + 1)
        y[(a + 9) // 20:(b + 9) // 20, p, 1] = 1
        for channel, center, width in [(0, a, 18), (2, b, 30)]:
            ix = np.arange(max(0, center // 20 - 5), min(frames, center // 20 + 6))
            peak = np.exp(-.5 * ((ix * 20 - center) / width) ** 2)
            y[ix, p, channel] = np.maximum(y[ix, p, channel], peak)
    return np.rint(y * 255).astype("u1")


def prepare(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    data = []
    for name in COUNTS:
        for wav, label in records(name, getattr(args, name.lower()), "train"):
            path = args.cache / f"{name}-{wav.parent.name}-{wav.stem}.npy"
            if not path.exists():
                tmp = path.with_suffix(".part.npy")
                np.save(tmp, extract(wav, label))
                tmp.replace(path)
            x = np.load(path, mmap_mode="r")
            data.append((x, targets(len(x), label)))
        print(f"Prepared {name}", flush=True)
    return data


def schedule(lengths, seed):
    """Keep pickup times for the harmonic mask when replacing windows with other sources."""
    rng = np.random.default_rng(seed)
    shape = (STEPS, BATCH)
    clips = rng.integers(0, 240, shape)
    starts = rng.integers(0, lengths[clips] - FRAMES + 1)
    shifts = rng.integers(-4, 5, shape)
    gain = rng.normal(0, .05, shape).astype("f")
    clock = np.cumsum(np.r_[0, lengths[:-1]])[clips] + starts

    rng = np.random.default_rng(seed + 1620)
    source = rng.permutation(np.repeat(np.arange(4), PER_SOURCE)).reshape(shape)
    clips[source == 1] += 240
    # At least one window per file, then stratify the remaining draws by duration.
    for group, ids in [(2, np.arange(480, 750)), (3, np.arange(750, 2040))]:
        n = lengths[ids]
        cuts = np.cumsum(n) / n.sum() * (PER_SOURCE - len(ids))
        counts = 1 + np.diff(np.rint(np.r_[0, cuts]).astype(int))
        pos = np.concatenate([(np.arange(c) + rng.random(c)) / c * (size - FRAMES + 1)
                              for c, size in zip(counts, n)])
        order = rng.permutation(len(pos))
        clips[source == group] = np.repeat(ids, counts)[order]
        starts[source == group] = pos[order].astype(int)
    starts = np.minimum(starts, lengths[clips] - FRAMES)
    return zip(clips, starts, shifts, gain, clock)


def batch(data, draw, device):
    clips, starts, shifts, gain, clock = draw
    inputs, labels = [], []
    for clip, start, shift in zip(clips, starts, shifts):
        x, y = data[clip]
        f = 4 - shift
        inputs.append(x[start:start+FRAMES, f:f+96])
        labels.append(y[start:start+FRAMES, f:f+48])
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    x = torch.as_tensor(np.stack(inputs), device=device).to(dtype) / 127
    x[..., :7] += torch.as_tensor(gain, device=device).to(dtype)[:, None, None, None]
    y = torch.as_tensor(np.stack(labels), device=device).float() / 255
    keep = (clock[:, None] % 16) != np.arange(8)
    mask = torch.as_tensor(keep, device=device).float() * (16 / 15)
    return x, y, mask[:, :, None, None, None]


def timing_loss(z, y, weight):
    """Marginalize a one-frame label shift near isolated onsets."""
    def window(x, radius):
        return F.avg_pool2d(x[:, None], (2 * radius + 1, 1), 1, (radius, 0), divisor_override=1)[:, 0]

    padded = F.pad(y, (0, 0, 1, 1))
    peak = (y >= .8) & (y > padded[:, :-2]) & (y >= padded[:, 2:])
    isolated = peak & (window(peak.float(), 8) == 1)
    isolated[:, :8] = isolated[:, -8:] = False
    costs = [window(F.binary_cross_entropy_with_logits(z, padded[:, i:i+FRAMES],
                    pos_weight=weight, reduction="none"), 3) for i in (2, 1, 0)]
    likelihood = torch.stack([math.log(p) - c for p, c in zip((.2, .6, .2), costs)], -1)
    return (isolated * (-torch.logsumexp(likelihood, -1) - costs[1])).mean() / 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in COUNTS:
        parser.add_argument("--" + name.lower(), required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".features"))
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--output", type=Path, default=Path("trained.pt"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    data = prepare(args)
    torch.manual_seed(args.seed)
    model = NanoGuitarPitch(args.seed).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.015, fused=device == "cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, .003, STEPS, pct_start=.085, div_factor=10., final_div_factor=10.)
    positive = torch.tensor([8., 3., 4.], device=device)
    weights = torch.tensor([1., .6, .18], device=device)
    draws = schedule(np.array([len(x) for x, _ in data]), args.seed)
    for step, draw in enumerate(draws, 1):
        x, y, mask = batch(data, draw, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x, mask)
            loss = F.binary_cross_entropy_with_logits(logits, y, weight=weights, pos_weight=positive)
        loss = loss + timing_loss(logits[..., 0].float(), y[..., 0], positive[0])
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 100 == 0:
            print(f"{step}/{STEPS}  loss {loss.item():.6f}", flush=True)
    torch.save(model.cpu().state_dict(), args.output)


if __name__ == "__main__":
    main()
