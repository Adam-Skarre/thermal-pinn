"""Use the trained surrogate as a differentiable design tool.

Task: for a given convection level m2, place the chip (x0, y0) inside the
allowed box to minimise peak temperature. The surrogate gives gradients of a
smooth peak (log-sum-exp) w.r.t. the chip position, so this is a few dozen
gradient steps instead of a brute-force sweep of solver runs. Every surrogate
answer is then re-checked with the solver.

usage: python scripts/design_optimization.py <run_name>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thermal_pinn.fdm import FDSolver
from thermal_pinn.models import build_model
from thermal_pinn.problem import TRAIN_BOX as BOX


def soft_peak(model, m2, x0, y0, n=48, beta=200.0):
    g = torch.linspace(0, 1, n + 1)
    X, Y = torch.meshgrid(g, g, indexing="ij")
    x, y = X.reshape(-1), Y.reshape(-1)
    th = model(x, y, torch.full_like(x, m2), x0.expand_as(x), y0.expand_as(x))
    return torch.logsumexp(beta * th, 0) / beta - np.log(th.numel()) / beta


def optimize(model, m2, starts=4, steps=60, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        p = torch.tensor([rng.uniform(BOX.x0_min, BOX.x0_max), rng.uniform(BOX.y0_min, BOX.y0_max)], requires_grad=True)
        opt = torch.optim.Adam([p], lr=0.03)
        for _ in range(steps):
            loss = soft_peak(model, m2, p[0], p[1])
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                p[0].clamp_(BOX.x0_min, BOX.x0_max); p[1].clamp_(BOX.y0_min, BOX.y0_max)
        val = soft_peak(model, m2, p[0], p[1]).item()
        if best is None or val < best[0]:
            best = (val, p.detach().numpy().copy())
    return best[1]


def main(name):
    torch.set_num_threads(2)
    cfg = json.load(open(ROOT / f"results/runs/{name}.json"))["config"]
    model = build_model(cfg)
    model.load_state_dict(torch.load(ROOT / f"results/checkpoints/{name}.pt"))
    model.eval()
    solver = FDSolver(128)
    out = []
    for m2 in (2.0, 20.0, 80.0):
        t = time.perf_counter(); xy = optimize(model, m2); t_sur = time.perf_counter() - t
        peak_at_sur = solver.solve(m2, *xy).max()
        t = time.perf_counter()
        grid = [(a, b) for a in np.linspace(BOX.x0_min, BOX.x0_max, 11) for b in np.linspace(BOX.y0_min, BOX.y0_max, 11)]
        peaks = [solver.solve(m2, a, b).max() for a, b in grid]
        t_bf = time.perf_counter() - t
        k = int(np.argmin(peaks))
        worst = float(np.max(peaks))
        row = {"m2": m2, "surrogate_xy": [float(v) for v in xy], "solver_peak_at_surrogate_xy": float(peak_at_sur),
               "bruteforce_xy": [float(v) for v in grid[k]], "bruteforce_peak": float(peaks[k]),
               "worst_peak_in_box": worst, "surrogate_seconds": t_sur, "bruteforce_seconds": t_bf, "bruteforce_solves": len(grid)}
        out.append(row)
        print(json.dumps(row))
    json.dump(out, open(ROOT / "results/design_optimization.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
