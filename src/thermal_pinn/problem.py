"""Problem definition: steady 2D conduction in a heat-spreader plate.

Physical setting
----------------
A thin rectangular heat-spreader plate (the base of a heat sink) carries a
localized heat source (a chip footprint). The left edge is bolted to a cold
plate / heat pipe and held at ambient temperature. The other three edges are
adiabatic. Heat also leaves through the plate faces by convection, which for a
thin plate (fin approximation) appears as a volumetric sink term.

Non-dimensional form on the unit square, theta = (T - T_amb) / dT_ref:

    laplace(theta) - m2 * theta + q(x, y; x0, y0) = 0      in (0,1)^2
    theta = 0                                               on x = 0
    d theta / dn = 0                                        on x = 1, y = 0, y = 1

with m2 = 2 h L^2 / (k t) the fin parameter (convection strength vs. in-plane
conduction) and q a normalized Gaussian source of total power 1 and width SIGMA
centered at (x0, y0).

Design parameters mu = (m2, x0, y0). The surrogate maps (x, y, mu) -> theta.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SIGMA = 0.05  # source half-width (chip footprint), sharp relative to the domain


@dataclass(frozen=True)
class ParamBox:
    """Box of design parameters. m2 is sampled log-uniformly."""

    m2_min: float = 1.0
    m2_max: float = 100.0
    x0_min: float = 0.25
    x0_max: float = 0.75
    y0_min: float = 0.25
    y0_max: float = 0.75

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Return (n, 3) array of [m2, x0, y0]."""
        lo, hi = math.log10(self.m2_min), math.log10(self.m2_max)
        m2 = 10.0 ** rng.uniform(lo, hi, n)
        x0 = rng.uniform(self.x0_min, self.x0_max, n)
        y0 = rng.uniform(self.y0_min, self.y0_max, n)
        return np.stack([m2, x0, y0], axis=1)


# Training / in-distribution box
TRAIN_BOX = ParamBox()
# Out-of-distribution boxes used only at test time
OOD_STRONG_CONVECTION = ParamBox(m2_min=100.0, m2_max=400.0)
OOD_SOURCE_NEAR_EDGE = ParamBox(x0_min=0.1, x0_max=0.25, y0_min=0.1, y0_max=0.9)


def source_np(x, y, x0, y0, sigma: float = SIGMA):
    """Normalized Gaussian heat source with unit total power (numpy)."""
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return np.exp(-r2 / (2.0 * sigma**2)) / (2.0 * math.pi * sigma**2)


def source_torch(x, y, x0, y0, sigma: float = SIGMA):
    """Same source, torch version (keeps autograd graph)."""
    import torch

    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return torch.exp(-r2 / (2.0 * sigma**2)) / (2.0 * math.pi * sigma**2)
