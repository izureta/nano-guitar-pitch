"""Transcribe one isolated guitar track with a single local checkpoint."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d
from scipy.special import expit

from .features import features
from .model import NanoGuitarPitch


class Note(NamedTuple):
    start_ms: int
    end_ms: int
    pitch: int


def decode(probabilities):
    onset, active = probabilities[:, :, 0], probabilities[:, :, 1]
    peaks = maximum_filter1d(onset, 5, axis=0, mode="constant")
    starts = (onset >= .45) & (onset == peaks) & (onset > np.pad(onset[:-1], ((1, 0), (0, 0))))
    notes = []
    last = {}
    for frame, key in zip(*np.where(starts)):
        start, pitch = int(frame) * 20, int(key) + 40
        stops = np.flatnonzero(active[frame + 2:, key] < .4)
        end = int(frame + 2 + stops[0]) * 20 if len(stops) else len(active) * 20
        if pitch in last:
            i = last[pitch]
            notes[i] = notes[i]._replace(end_ms=min(notes[i].end_ms, start))
        last[pitch] = len(notes)
        notes.append(Note(start, end, pitch))
    return notes


class Transcriber:
    def __init__(self, weights=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        path = weights or Path(__file__).with_name("weights.pt")
        self.model = NanoGuitarPitch()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.to(self.device, memory_format=torch.channels_last).eval()
        self.bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

    @torch.inference_mode()
    def predict(self, x):
        # Decode once across all windows so held notes survive chunk boundaries.
        logits = []
        for start in range(0, len(x), 192):
            lo = max(0, start - 24)
            chunk = torch.as_tensor(x[lo:start+216, 4:100], device=self.device).float() / 127
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                out = self.model(chunk[None])[0].float()
            logits.append(out[start-lo:start-lo+192])
        bias = np.log(np.array([8, 3, 4], dtype="f"))
        return decode(expit(torch.cat(logits).cpu().numpy() - bias))

    def transcribe(self, wav):
        return self.predict(features(*wavfile.read(wav)))
