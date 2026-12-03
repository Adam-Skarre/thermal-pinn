"""Network architectures for the parametric surrogate theta(x, y; m2, x0, y0)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .problem import SIGMA


def normalize_inputs(x, y, m2, x0, y0):
    """Map the raw inputs to roughly [-1, 1] on the training box."""
    return torch.stack(
        [2 * x - 1, 2 * y - 1, torch.log10(m2) - 1.0, (x0 - 0.5) / 0.25, (y0 - 0.5) / 0.25],
        dim=-1,
    )


class PlainEncoding(nn.Module):
    out_dim = 5

    def forward(self, x, y, m2, x0, y0):
        return normalize_inputs(x, y, m2, x0, y0)


class SourceRelativeFourierEncoding(nn.Module):
    """Normalized inputs + random Fourier features of the source-relative position.

    The solution has a sharp peak that *moves* with (x0, y0). A plain MLP must
    learn that translation from scratch; feeding (x - x0, y - y0) lets the
    peak's shape be represented once and reused for every source location.
    Fourier features of those coordinates counter the spectral bias of MLPs
    toward smooth functions, which matters because the source width SIGMA is
    1/20 of the domain.
    """

    def __init__(self, n_features: int = 32, scale: float = 2.0, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(2, n_features, generator=g) * scale)
        self.n_features = n_features
        self.out_dim = 5 + 2 + 2 * n_features

    def forward(self, x, y, m2, x0, y0):
        base = normalize_inputs(x, y, m2, x0, y0)
        rel = torch.stack([(x - x0), (y - y0)], dim=-1) / (4 * SIGMA)  # O(1) near the source
        if self.n_features == 0:
            return torch.cat([base, rel], dim=-1)
        proj = 2 * math.pi * rel @ self.B
        return torch.cat([base, rel, torch.sin(proj), torch.cos(proj)], dim=-1)


class Surrogate(nn.Module):
    """MLP surrogate, optionally with the Dirichlet condition built in.

    hard_bc=True returns theta = x * N(...), which is exactly zero on the cold
    edge x = 0 for any weights, removing one loss term (and one failure mode).
    """

    def __init__(self, encoding: nn.Module, width: int = 64, depth: int = 4, hard_bc: bool = False):
        super().__init__()
        self.encoding = encoding
        layers, d = [], encoding.out_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.hard_bc = hard_bc
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, m2, x0, y0):
        out = self.net(self.encoding(x, y, m2, x0, y0)).squeeze(-1)
        return x * out if self.hard_bc else out


def build_model(cfg: dict) -> Surrogate:
    enc_cfg = cfg.get("encoding", "plain")
    if enc_cfg == "plain":
        enc = PlainEncoding()
    elif enc_cfg == "source_relative":
        enc = SourceRelativeFourierEncoding(n_features=0)
    elif enc_cfg == "source_fourier":
        enc = SourceRelativeFourierEncoding(
            n_features=cfg.get("n_fourier", 32), scale=cfg.get("fourier_scale", 2.0), seed=cfg.get("seed", 0)
        )
    else:
        raise ValueError(f"unknown encoding {enc_cfg}")
    return Surrogate(enc, width=cfg.get("width", 64), depth=cfg.get("depth", 4), hard_bc=cfg.get("hard_bc", False))
