"""Magnitude, attack and phase features on a semitone grid."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d
from scipy.signal import resample_poly

HZ = 440 * 2 ** ((np.arange(24, 128) - 69) / 12)
HOP = 240  # 20 ms at 12 kHz


def features(rate, samples):
    if samples.ndim not in (1, 2) or not samples.size or rate <= 0 or not np.isfinite(samples).all():
        raise ValueError("Expected finite, nonempty WAV audio")
    y = samples.astype("f")
    if samples.dtype.kind == "u":
        y -= 128  # unsigned 8-bit PCM
    if y.ndim == 2:
        y = y.mean(1)
    y = resample_poly(y, 12000, rate)
    y /= np.std(y) + 1e-7

    # Keep FFT memory bounded. The margins include the 81-frame normalization window.
    result = np.empty(((len(y) + HOP - 1) // HOP, 104, 16), dtype="i1")
    for start in range(0, len(result), 1024):
        lo = max(start - 64, 0)
        end = min(start + 1024, len(result))
        part = _block(y[lo * HOP:(end + 64) * HOP])
        result[start:end] = part[start - lo:end - lo]
    return result


def _block(y):
    def spectrum(n):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, n // 2), n + 1)[::HOP]
        fft = rfft(frames * (np.hanning(n + 1).astype("f") * (4 / n)), n=4096, axis=1)
        fft *= np.exp(1j * np.pi * n / 4096 * np.arange(2049)).astype("complex64")

        def sample(shift):
            pos = (HZ * 4096 / 12000 * 2 ** (shift / 36)).clip(0, 2047.99)
            i = pos.astype(int)
            frac = (pos - i).astype("f")
            return (fft[:, i] * (1 - frac) + fft[:, i + 1] * frac) * (HZ < 5790)

        return sample(0), sample(-1), sample(1)

    a, left, right = spectrum(2160)
    b, low, high = spectrum(960)
    c, _, _ = spectrum(480)
    scale = maximum_filter1d(abs(a).max(1), 81).clip(.02)[:, None]

    def lag(x, k):
        return np.concatenate([np.repeat(x[:1], k, axis=0), x[:-k]])[:len(x)]

    mags = [np.log1p(3000 * abs(z) / scale) for z in (a, left, right, b, low, high, c)]
    fields = [(m - 3.5) / 5 for m in mags]
    fields.extend((m - lag(m, k)) / 4 for m, k in zip(mags[::3], (3, 2, 1)))
    for z, k in ((a, 2), (b, 1), (c, 1)):
        u = z * lag(z, k).conj() * np.exp(-2j * np.pi * .02 * k * HZ).astype("complex64")
        phase = u / (abs(u) + (scale * .002) ** 2)
        fields.extend((phase.real, phase.imag))
    return np.rint(np.stack(fields, -1).clip(-1, 1) * 127).astype("i1")
