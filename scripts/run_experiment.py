"""Train one configuration/seed and evaluate on every held-out test set.

usage: python scripts/run_experiment.py <run_name> <seed>
writes results/runs/<run_name>_s<seed>.json and results/checkpoints/<run_name>_s<seed>.pt
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thermal_pinn.evaluate import TEST_SETS, field_metrics, make_test_set, make_training_data, predict_fields, summarize
from thermal_pinn.models import build_model
from thermal_pinn.pinn import train_data_driven, train_pinn


def load_cfg(name: str, seed: int) -> dict:
    spec = yaml.safe_load(open(ROOT / "configs/experiments.yaml"))
    cfg = {**spec["defaults"], **spec["runs"][name]}
    cfg.pop("seeds")
    cfg["seed"] = seed
    return cfg


def main(name: str, seed: int):
    torch.set_num_threads(1)
    cfg = load_cfg(name, seed)
    model = build_model(cfg)
    data = None
    if cfg["kind"] in ("data", "hybrid"):
        # training designs use a seed disjoint from every test/validation seed
        data = make_training_data(cfg["n_cases"], seed=500 + seed)
    if cfg["kind"] == "data":
        hist = train_data_driven(model, data, cfg, verbose=False)
    else:
        hist = train_pinn(model, cfg, data=data, verbose=False)

    out = {"name": name, "seed": seed, "config": cfg, "history": hist,
           "n_params": sum(p.numel() for p in model.parameters()), "test": {}}
    for ts in TEST_SETS:
        ref = make_test_set(ts)
        pred, sec = predict_fields(model, ref["params"])
        m = field_metrics(pred, ref["fields"])
        out["test"][ts] = {"summary": summarize(m), "per_case": {k: v.tolist() for k, v in m.items()},
                           "params": ref["params"].tolist(),
                           "surrogate_seconds_per_case": sec, "solver_seconds_per_case": ref["solver_seconds_per_case"]}
    (ROOT / "results/runs").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/checkpoints").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / f"results/runs/{name}_s{seed}.json", "w"))
    torch.save(model.state_dict(), ROOT / f"results/checkpoints/{name}_s{seed}.pt")
    s = out["test"]["in_distribution"]["summary"]
    print(f"{name} s{seed}: L2 med {s['rel_l2']['median']:.4f} peak med {s['peak_err']['median']:.4f} "
          f"({hist['train_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
