"""Reference datasets and evaluation metrics.

Metrics are chosen for the design use-case, not just field accuracy:
  rel_l2      relative L2 error of the whole temperature field
  peak_err    relative error in peak temperature (junction temperature)
  peak_dist   distance between predicted and true hot-spot location
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .fdm import FDSolver
from .problem import TRAIN_BOX, OOD_SOURCE_NEAR_EDGE, OOD_STRONG_CONVECTION, ParamBox

TEST_SETS: dict[str, tuple[ParamBox, int, int]] = {
    # name: (box, n_cases, seed) -- seeds differ from any training seed
    "in_distribution": (TRAIN_BOX, 64, 1001),
    "ood_strong_convection": (OOD_STRONG_CONVECTION, 32, 1002),
    "ood_source_near_edge": (OOD_SOURCE_NEAR_EDGE, 32, 1003),
}
# Used only for hyperparameter choices; never for reported numbers.
VALIDATION_SET = (TRAIN_BOX, 24, 2001)


def solve_many(params: np.ndarray, n: int = 128) -> tuple[np.ndarray, float]:
    s = FDSolver(n)
    t = time.perf_counter()
    fields = np.stack([s.solve(*p) for p in params])
    return fields, (time.perf_counter() - t) / len(params)


def make_test_set(name: str, n: int = 128) -> dict:
    box, k, seed = VALIDATION_SET if name == "validation" else TEST_SETS[name]
    params = box.sample(k, np.random.default_rng(seed))
    fields, sec = solve_many(params, n)
    return {"params": params, "fields": fields, "solver_seconds_per_case": sec, "n": n}


def make_training_data(n_cases: int, seed: int, n: int = 64):
    """Solver samples for the data-driven / hybrid models, flattened to points."""
    params = TRAIN_BOX.sample(n_cases, np.random.default_rng(seed))
    fields, _ = solve_many(params, n)
    g = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(g, g, indexing="ij")
    cols = []
    for p, f in zip(params, fields):
        k = X.size
        cols.append(np.stack([X.ravel(), Y.ravel(), np.full(k, p[0]), np.full(k, p[1]), np.full(k, p[2]), f.ravel()], 1))
    arr = torch.as_tensor(np.concatenate(cols), dtype=torch.float32)
    return tuple(arr[:, i] for i in range(6))


@torch.no_grad()
def predict_fields(model, params: np.ndarray, n: int = 128) -> tuple[np.ndarray, float]:
    g = torch.linspace(0, 1, n + 1)
    X, Y = torch.meshgrid(g, g, indexing="ij")
    x, y = X.reshape(-1), Y.reshape(-1)
    out = []
    t = time.perf_counter()
    for p in params:
        m2, x0, y0 = (torch.full_like(x, float(v)) for v in p)
        out.append(model(x, y, m2, x0, y0).reshape(n + 1, n + 1))
    sec = (time.perf_counter() - t) / len(params)
    return torch.stack(out).numpy(), sec


def field_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    n = ref.shape[-1] - 1
    rel_l2 = np.linalg.norm((pred - ref).reshape(len(ref), -1), axis=1) / np.linalg.norm(ref.reshape(len(ref), -1), axis=1)
    pk_ref, pk_pred = ref.reshape(len(ref), -1).max(1), pred.reshape(len(ref), -1).max(1)
    peak_err = np.abs(pk_pred - pk_ref) / pk_ref
    i_ref = np.array(np.unravel_index(ref.reshape(len(ref), -1).argmax(1), ref.shape[1:])).T
    i_pred = np.array(np.unravel_index(pred.reshape(len(ref), -1).argmax(1), ref.shape[1:])).T
    peak_dist = np.linalg.norm(i_ref - i_pred, axis=1) / n
    return {"rel_l2": rel_l2, "peak_err": peak_err, "peak_dist": peak_dist}


def summarize(m: dict) -> dict:
    out = {}
    for k, v in m.items():
        out[k] = {"mean": float(np.mean(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(np.max(v))}
    return out
