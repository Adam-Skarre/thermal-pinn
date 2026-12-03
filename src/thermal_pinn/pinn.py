"""Physics-informed training: residuals, collocation sampling, loss balancing.

Each technique is switchable from the config so the ablation in
scripts/run_ablation.py can attribute error reductions to single changes.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .problem import SIGMA, TRAIN_BOX, source_torch


def _grad(out, inp):
    return torch.autograd.grad(out, inp, torch.ones_like(out), create_graph=True)[0]


def pde_residual(model, x, y, m2, x0, y0):
    """r = lap(theta) - m2*theta + q. Zero for the exact solution."""
    x = x.requires_grad_(True)
    y = y.requires_grad_(True)
    th = model(x, y, m2, x0, y0)
    tx, ty = _grad(th, x), _grad(th, y)
    txx, tyy = _grad(tx, x), _grad(ty, y)
    return txx + tyy - m2 * th + source_torch(x, y, x0, y0)


def neumann_residual(model, x, y, m2, x0, y0, normal: str):
    var = x if normal == "x" else y
    var.requires_grad_(True)
    th = model(x, y, m2, x0, y0)
    return _grad(th, var)


# ----------------------------------------------------------------------------- sampling
def _params(n, rng):
    p = torch.as_tensor(TRAIN_BOX.sample(n, rng), dtype=torch.float32)
    return p[:, 0], p[:, 1], p[:, 2]


def sample_uniform(n, rng):
    m2, x0, y0 = _params(n, rng)
    xy = torch.as_tensor(rng.uniform(0, 1, (n, 2)), dtype=torch.float32)
    return xy[:, 0], xy[:, 1], m2, x0, y0


def sample_source_aware(n, rng, frac: float = 0.5, spread: float = 2.0):
    """Half the points uniform, half Gaussian around the (known) source centre."""
    x, y, m2, x0, y0 = sample_uniform(n, rng)
    k = int(frac * n)
    noise = torch.as_tensor(rng.normal(0, spread * SIGMA, (k, 2)), dtype=torch.float32)
    x[:k] = (x0[:k] + noise[:, 0]).clamp(0, 1)
    y[:k] = (y0[:k] + noise[:, 1]).clamp(0, 1)
    return x, y, m2, x0, y0


def sample_edge(n, rng, edge: str):
    x, y, m2, x0, y0 = sample_uniform(n, rng)
    if edge == "left":
        x = torch.zeros_like(x)
    elif edge == "right":
        x = torch.ones_like(x)
    elif edge == "bottom":
        y = torch.zeros_like(y)
    elif edge == "top":
        y = torch.ones_like(y)
    return x, y, m2, x0, y0


class RADSampler:
    """Residual-based adaptive distribution (Wu et al., CMAME 2023).

    Keeps a pool of candidate points and draws each batch with probability
    p ~ |r|^k / mean(|r|^k) + c. The pool and its residuals are refreshed
    every `refresh` steps.
    """

    def __init__(self, pool_size=20000, k=1.0, c=1.0, refresh=500):
        self.pool_size, self.k, self.c, self.refresh = pool_size, k, c, refresh
        self.pool, self.prob = None, None

    def update(self, model, rng):
        pts = sample_uniform(self.pool_size, rng)
        res = []
        for i in range(0, self.pool_size, 4096):
            chunk = [t[i : i + 4096].clone() for t in pts]
            res.append(pde_residual(model, *chunk).detach().abs())
        r = torch.cat(res) ** self.k
        p = r / r.mean() + self.c
        self.pool, self.prob = pts, (p / p.sum()).numpy().astype(np.float64)
        self.prob /= self.prob.sum()

    def sample(self, n, rng):
        idx = rng.choice(self.pool_size, size=n, replace=True, p=self.prob)
        return tuple(t[idx].clone() for t in self.pool)


def source_power(x0, y0, sigma: float = SIGMA):
    """Exact power of the Gaussian source that falls inside the unit square."""
    a = 1.0 / (math.sqrt(2.0) * sigma)
    fx = 0.5 * (torch.erf((1 - x0) * a) + torch.erf(x0 * a))
    fy = 0.5 * (torch.erf((1 - y0) * a) + torch.erf(y0 * a))
    return fx * fy


def energy_balance_residual(model, rng, n_params: int = 8, n_side: int = 24):
    """Global first-law check per design: Q_in - Q_convected - Q_cold_edge.

    The local PDE residual penalizes a smooth error e only through
    (lap e - m2 e), which is tiny for smooth e and small m2, while the source
    region contributes residuals ~1/sigma^2. This integral constraint acts on
    exactly the global mode the local residual under-weights. Integrals use a
    jittered n_side x n_side grid (interior) and n_side*4 jittered points
    (cold edge) per design to keep Monte-Carlo noise low.
    """
    m2, x0, y0 = _params(n_params, rng)
    g = (torch.arange(n_side, dtype=torch.float32) + 0.5) / n_side
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    k = n_side * n_side
    jit = torch.as_tensor(rng.uniform(-0.5, 0.5, (n_params, k, 2)), dtype=torch.float32) / n_side
    xi = (gx.reshape(1, -1) + jit[..., 0]).reshape(-1)
    yi = (gy.reshape(1, -1) + jit[..., 1]).reshape(-1)
    rep = lambda t, n: t.repeat_interleave(n)
    th = model(xi, yi, rep(m2, k), rep(x0, k), rep(y0, k)).reshape(n_params, k)
    q_conv = m2 * th.mean(1)
    ne = 4 * n_side
    ye = torch.as_tensor(rng.uniform(0, 1, n_params * ne), dtype=torch.float32)
    xe = torch.zeros_like(ye).requires_grad_(True)
    the = model(xe, ye, rep(m2, ne), rep(x0, ne), rep(y0, ne))
    q_wall = _grad(the, xe).reshape(n_params, ne).mean(1)
    return source_power(x0, y0) - q_conv - q_wall


# ----------------------------------------------------------------------------- training
def _flat_grads(model, loss):
    gs = torch.autograd.grad(loss, [p for p in model.parameters()], retain_graph=True, allow_unused=True)
    return torch.cat([g.reshape(-1) for g in gs if g is not None])


def _balance_ratio(g_r, g_k, method: str) -> float:
    """Target weight for a loss term given parameter gradients.

    max_mean  : max|g_r| / mean|g_k|   (Wang, Teng & Perdikaris, SISC 2021)
    grad_norm : ||g_r||_2 / ||g_k||_2  (Wang et al., "An expert's guide", 2023)

    With a sharp source the residual gradient has a few huge entries, so
    max_mean overshoots by orders of magnitude (see docs/EXPERIMENT_LOG.md).
    """
    if method == "max_mean":
        return (g_r.abs().max() / (g_k.abs().mean() + 1e-12)).item()
    if method == "grad_norm":
        return (g_r.norm() / (g_k.norm() + 1e-12)).item()
    raise ValueError(method)


def train_pinn(model, cfg: dict, data=None, log_every: int = 250, verbose: bool = True) -> dict:
    """Train a (parametric) PINN.

    cfg keys: steps, lr, n_int, n_bc, sampling ('uniform'|'source_aware'|'rad'),
              loss_balancing ('none'|'max_mean'|'grad_norm'), seed, data_weight (hybrid only)
    data: optional tuple (x, y, m2, x0, y0, theta) of solver samples (hybrid PINN).
    """
    rng = np.random.default_rng(cfg.get("seed", 0))
    torch.manual_seed(cfg.get("seed", 0))
    steps, n_int, n_bc = cfg.get("steps", 6000), cfg.get("n_int", 2048), cfg.get("n_bc", 256)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps))  # 1e-3 -> 1e-4
    sampling = cfg.get("sampling", "uniform")
    rad = RADSampler(refresh=cfg.get("rad_refresh", 500)) if sampling == "rad" else None
    balance = cfg.get("loss_balancing", "none")  # 'none' | 'max_mean' | 'grad_norm'
    if balance is True:
        balance = "max_mean"
    if balance is False:
        balance = "none"
    lam = {"neumann": 1.0, "dirichlet": 1.0, "energy": 1.0, "data": cfg.get("data_weight", 1.0)}
    hist = {"step": [], "loss_pde": [], "loss_neumann": [], "loss_dirichlet": [], "loss_energy": [],
            "loss_data": [], "lam_neumann": [], "lam_dirichlet": [], "lam_energy": []}
    t0 = time.time()

    for step in range(steps):
        if sampling == "uniform":
            pts = sample_uniform(n_int, rng)
        elif sampling == "source_aware":
            pts = sample_source_aware(n_int, rng)
        elif sampling == "rad":
            if step % rad.refresh == 0:
                rad.update(model, rng)
            pts = rad.sample(n_int, rng)
        else:
            raise ValueError(sampling)

        losses = {"pde": pde_residual(model, *pts).pow(2).mean()}
        neu = [neumann_residual(model, *sample_edge(n_bc, rng, "right"), "x"),
               neumann_residual(model, *sample_edge(n_bc, rng, "bottom"), "y"),
               neumann_residual(model, *sample_edge(n_bc, rng, "top"), "y")]
        losses["neumann"] = torch.cat(neu).pow(2).mean()
        if not model.hard_bc:
            losses["dirichlet"] = model(*sample_edge(n_bc, rng, "left")).pow(2).mean()
        if cfg.get("energy_loss", False):
            losses["energy"] = energy_balance_residual(model, rng).pow(2).mean()
        if data is not None:
            idx = torch.as_tensor(rng.integers(0, len(data[0]), cfg.get("n_data", 2048)))
            d = [t[idx] for t in data]
            losses["data"] = (model(*d[:5]) - d[5]).pow(2).mean()

        # Learning-rate-annealing loss balancing (Wang, Teng & Perdikaris, SISC 2021)
        if balance != "none" and step % 100 == 0:
            g_r = _flat_grads(model, losses["pde"])
            for key in ("neumann", "dirichlet", "energy", "data"):
                if key in losses:
                    g_k = _flat_grads(model, losses[key])
                    lam_hat = _balance_ratio(g_r, g_k, balance)
                    lam[key] = 0.9 * lam[key] + 0.1 * lam_hat

        total = losses["pde"] + sum(lam[k] * v for k, v in losses.items() if k != "pde")
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        sched.step()

        if step % log_every == 0 or step == steps - 1:
            hist["step"].append(step)
            for k in ("pde", "neumann", "dirichlet", "energy", "data"):
                hist[f"loss_{k}"].append(losses[k].item() if k in losses else math.nan)
            hist["lam_neumann"].append(lam["neumann"])
            hist["lam_dirichlet"].append(lam["dirichlet"])
            hist["lam_energy"].append(lam["energy"])
            if verbose:
                msg = " ".join(f"{k}={float(v):.3e}" for k, v in losses.items())
                print(f"[{step:5d}] {msg} lamN={lam['neumann']:.1f} ({time.time()-t0:.0f}s)", flush=True)
    hist["train_seconds"] = time.time() - t0
    return hist


def train_data_driven(model, data, cfg: dict, log_every: int = 250, verbose: bool = True) -> dict:
    """Pure supervised baseline: fit solver fields with MSE, no physics."""
    rng = np.random.default_rng(cfg.get("seed", 0))
    torch.manual_seed(cfg.get("seed", 0))
    steps = cfg.get("steps", 6000)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 ** (s / steps))
    hist = {"step": [], "loss_data": []}
    t0 = time.time()
    for step in range(steps):
        idx = torch.as_tensor(rng.integers(0, len(data[0]), cfg.get("n_data", 4096)))
        d = [t[idx] for t in data]
        loss = (model(*d[:5]) - d[5]).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            hist["step"].append(step)
            hist["loss_data"].append(loss.item())
            if verbose:
                print(f"[{step:5d}] data={float(loss):.3e} ({time.time()-t0:.0f}s)", flush=True)
    hist["train_seconds"] = time.time() - t0
    return hist
