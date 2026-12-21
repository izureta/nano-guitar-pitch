"""Polyphonic transcription on a 50 Hz grid. Axes inside convolutions are B,C,time,pitch."""

import torch
from torch import nn
from torch.nn import functional as F

OFFSETS = (-12, 0, 12, 19, 24, 28, 31, 34)


class Partials(torch.autograd.Function):
    """Accumulate overlapping gradients in the same order as checkpoint training."""

    @staticmethod
    def forward(ctx, x):
        return torch.stack([x[:, :, 12+d:60+d] for d in OFFSETS], dim=3)

    @staticmethod
    def backward(ctx, grad):
        result = grad.new_zeros((*grad.shape[:2], 96, 24))
        for i, d in enumerate(OFFSETS):
            result[:, :, 12+d:60+d].add_(grad[:, :, :, i])
        return result


def conv(inputs, outputs, kernel=3, dilation=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, dilation=(dilation, 1),
                  padding=(dilation * (kernel // 2), kernel // 2), bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(),
    )


def projection(inputs=48, outputs=48, length=1):
    layer = nn.Conv2d(inputs, outputs, (length, 1), padding=(length // 2, 0), bias=False)
    nn.init.zeros_(layer.weight)
    return layer


def strums(x):
    """Look for energy moving up or down the strings over four adjacent frames."""
    n, p = x.shape[-2:]
    bands = F.avg_pool2d(F.pad(x.float(), (29, 29, 2, 2)), (1, 12), 1)

    def sweep(direction):
        def at(t, f):
            i, j = 2 + direction * t, 29 + f
            return bands[:, :, i:i+n, j:j+p]
        return (at(-2, -29) + at(-1, -17) + at(1, 6) + at(2, 18)) * 0.25

    return torch.cat([sweep(1), sweep(-1)], dim=1)


def delayed_bands(values, logits):
    b, _, n, p = values.shape
    bands = F.avg_pool2d(F.pad(values.float(), (26, 26, 2, 2)), (1, 24), 1)
    sides = torch.stack([bands[..., :p], bands[..., 29:29+p]], dim=1)
    weights = logits.float().reshape(b, 2, 5, n, p).softmax(2)
    return sum(sides[:, :, :, i:i+n] * weights[:, :, i:i+1] for i in range(5)).flatten(1, 2)


def intervals(x, table):
    """Share a learned interval distribution across the twelve possible roots."""
    b, c, n, _ = x.shape
    chroma = x.float().reshape(b, c, n, 4, 12).mean(3)
    weights = table.softmax(-1)
    matrix = torch.stack([weights.roll(i, -1) for i in range(12)], dim=1)
    signal = chroma.permute(1, 0, 2, 3).reshape(c, b*n, 12)
    mixed = torch.bmm(signal, matrix.transpose(1, 2))
    return mixed.reshape(c, b, n, 12).permute(1, 0, 2, 3)


def attention(x):
    b, _, n, p = x.shape
    q, k, v = x.permute(0, 2, 3, 1).reshape(b*n, p, 32).float().split((8, 8, 16), -1)
    summary = torch.bmm(k.softmax(1).transpose(1, 2), v)
    return torch.bmm(q.softmax(-1), summary).reshape(b, n, p, 16).permute(0, 3, 1, 2)


class Context(nn.Module):
    """Cross-pitch interactions between the second and third residual blocks."""

    def __init__(self, seed):
        super().__init__()
        self.strum = projection(96)
        self.envelope = projection(length=5)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 5001)
            self.rhythm = nn.GRU(48, 24, bidirectional=True, batch_first=True)
            torch.random.default_generator.manual_seed(seed + 12001)
            self.values = nn.Conv2d(48, 16, 1, bias=False)
            torch.random.default_generator.manual_seed(seed + 11001)
            self.qkv = nn.Conv2d(48, 32, 1, bias=False)
        self.pulse = projection()
        self.delays = projection(outputs=10)
        self.lag = projection(32)
        self.table = nn.Parameter(torch.zeros(48, 12))
        self.chroma = projection(length=5)
        self.query = projection(16, length=5)
        self.shared = projection(length=5)
        self.direction = projection(length=5)

    def forward(self, h):
        h = h * (1 + self.strum(strums(h)).tanh())
        h = h * (1 + self.envelope(h.mean(-1, keepdim=True)).tanh())
        with torch.autocast("cuda", enabled=False):
            pulse = self.rhythm(h.float().mean(-1).transpose(1, 2).contiguous())[0]
        h = h * (1 + self.pulse(pulse.transpose(1, 2).unsqueeze(-1)).tanh())
        h = h * (1 + self.lag(delayed_bands(self.values(h), self.delays(h))).tanh())
        with torch.autocast("cuda", enabled=False):
            harmony = intervals(h, self.table)
        h = h * (1 + self.chroma(harmony).tanh().repeat(1, 1, 1, 4))
        qkv = self.qkv(h)
        with torch.autocast("cuda", enabled=False):
            notes = attention(qkv)
        h = h * (1 + self.query(notes).tanh())
        h = h + self.shared(h.mean(-1, keepdim=True))
        wide = F.avg_pool2d(F.pad(h, (13, 13, 0, 0)), (1, 11), 1)
        return h + self.direction(wide[..., :48] - wide[..., 16:64])


class NanoGuitarPitch(nn.Module):
    """[batch, time, 96, 16] features → [batch, time, 48, 3] onset, activity, offset logits."""

    def __init__(self, seed=521):
        super().__init__()
        self.stem = nn.Sequential(conv(16, 24), conv(24, 24))
        self.fuse = conv(192, 48, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(conv(48, 48, 3, d), nn.Conv2d(48, 48, 1, bias=False), nn.BatchNorm2d(48))
            for d in (1, 2, 4, 8)
        )
        self.head = nn.Sequential(conv(48, 32), nn.Conv2d(32, 3, 1))
        self.memory = nn.GRU(48, 24, bidirectional=True, batch_first=True)
        self.context = Context(seed)

    def forward(self, x, mask=None):
        b, n = x.shape[:2]
        h = self.stem(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        h = Partials.apply(h).reshape(b, n, 48, 192).permute(0, 3, 1, 2)
        if mask is not None:
            h = (h.reshape(b, 8, 24, n, 48) * mask.to(h.dtype)).reshape_as(h)
        h = self.fuse(h)
        for i, block in enumerate(self.blocks):
            h = F.silu(h + block(h))
            if i == 1:
                h = self.context(h)
        with torch.autocast("cuda", enabled=False):
            seq = h.permute(0, 3, 2, 1).reshape(b*48, n, 48).float()
            history = self.memory(seq)[0].view(b, 48, n, 48).permute(0, 3, 2, 1)
        return self.head(h + history.to(h.dtype)).permute(0, 2, 3, 1)
