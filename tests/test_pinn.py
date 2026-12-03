import math

import numpy as np
import torch

from thermal_pinn.models import build_model
from thermal_pinn.pinn import energy_balance_residual, pde_residual, source_power
from thermal_pinn.problem import source_torch


class Analytic(torch.nn.Module):
    """theta = sin(pi x / 2) cos(pi y): known Laplacian, used to check autograd residuals."""

    hard_bc = True

    def forward(self, x, y, m2, x0, y0):
        return torch.sin(0.5 * math.pi * x) * torch.cos(math.pi * y)


def test_pde_residual_matches_analytic():
    n = 64
    g = torch.Generator().manual_seed(0)
    x, y = torch.rand(n, generator=g), torch.rand(n, generator=g)
    m2, x0, y0 = torch.full((n,), 7.0), torch.full((n,), 0.4), torch.full((n,), 0.6)
    r = pde_residual(Analytic(), x.clone(), y.clone(), m2, x0, y0)
    th = torch.sin(0.5 * math.pi * x) * torch.cos(math.pi * y)
    expected = -(0.25 * math.pi**2 + math.pi**2) * th - m2 * th + source_torch(x, y, x0, y0)
    torch.testing.assert_close(r, expected, rtol=1e-4, atol=1e-4)


def test_hard_bc_is_exact():
    model = build_model({"encoding": "plain", "hard_bc": True})
    y = torch.rand(100)
    z = torch.zeros(100)
    out = model(z, y, torch.full((100,), 10.0), torch.full((100,), 0.5), torch.full((100,), 0.5))
    assert torch.all(out == 0)


def test_source_power_inside_box_is_one():
    p = source_power(torch.tensor([0.5, 0.3]), torch.tensor([0.5, 0.7]))
    torch.testing.assert_close(p, torch.ones(2), rtol=1e-5, atol=1e-5)


def test_source_power_clipped_at_edge():
    # a source centred on an edge loses half its power to outside the domain
    p = source_power(torch.tensor([0.0]), torch.tensor([0.5]))
    torch.testing.assert_close(p, torch.tensor([0.5]), rtol=1e-5, atol=1e-5)


def test_energy_residual_shape_and_finite():
    model = build_model({"encoding": "plain", "hard_bc": True})
    r = energy_balance_residual(model, np.random.default_rng(0), n_params=4, n_side=8)
    assert r.shape == (4,) and torch.isfinite(r).all()
