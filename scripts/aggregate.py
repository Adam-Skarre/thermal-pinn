"""Aggregate results/runs/*.json into results/summary.json and results/summary.md."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "A_vanilla": "A. Vanilla PINN (soft BCs, equal weights)",
    "B_hard_bc": "B. + hard Dirichlet constraint",
    "C_balanced": "C. + grad-norm loss balancing",
    "D_maxmean_bal": "D. C with max/mean balancing (2021 rule)",
    "E_source_sampling": "E. C with source-aware sampling",
    "F_rad_sampling": "F. C with RAD adaptive sampling",
    "G_energy_loss": "G. C + energy-balance loss",
    "H_wide": "H. C with wider net (5x128)",
    "I_data_16": "I. Data-only MLP, 16 solver solutions",
    "J_data_64": "J. Data-only MLP, 64 solver solutions",
    "K_hybrid_16": "K. Hybrid: C + 16 solver solutions",
}
SETS = ["in_distribution", "ood_strong_convection", "ood_source_near_edge"]


def main():
    runs = defaultdict(list)
    for f in sorted((ROOT / "results/runs").glob("*.json")):
        r = json.load(open(f))
        runs[r["name"]].append(r)

    summary = {}
    for name in LABELS:
        if name not in runs:
            continue
        rs = runs[name]
        entry = {"label": LABELS[name], "seeds": [r["seed"] for r in rs], "n_params": rs[0]["n_params"],
                 "train_seconds": float(np.mean([r["history"]["train_seconds"] for r in rs]))}
        for s in SETS:
            for metric in ("rel_l2", "peak_err"):
                for stat in ("median", "p90"):
                    vals = [r["test"][s]["summary"][metric][stat] for r in rs]
                    entry[f"{s}.{metric}.{stat}"] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
        t = rs[0]["test"]["in_distribution"]
        entry["solver_ms"] = 1e3 * t["solver_seconds_per_case"]
        entry["surrogate_ms"] = 1e3 * t["surrogate_seconds_per_case"]
        summary[name] = entry
    json.dump(summary, open(ROOT / "results/summary.json", "w"), indent=1)

    def pct(e, key):
        v = e[key]
        if v["max"] - v["min"] < 1e-12:
            return f"{100*v['mean']:.1f}%"
        return f"{100*v['mean']:.1f}% ({100*v['min']:.1f}–{100*v['max']:.1f})"

    lines = ["| Configuration | seeds | Field error, median | Field error, p90 | Peak-T error, median | Peak-T error, p90 |",
             "|---|---|---|---|---|---|"]
    for name, e in summary.items():
        p = "in_distribution"
        lines.append(f"| {e['label']} | {len(e['seeds'])} | {pct(e, p+'.rel_l2.median')} | {pct(e, p+'.rel_l2.p90')} | "
                     f"{pct(e, p+'.peak_err.median')} | {pct(e, p+'.peak_err.p90')} |")
    lines += ["", "| Configuration | OOD strong convection: field / peak | OOD source near edge: field / peak |", "|---|---|---|"]
    for name, e in summary.items():
        a, b = "ood_strong_convection", "ood_source_near_edge"
        lines.append(f"| {e['label']} | {100*e[a+'.rel_l2.median']['mean']:.1f}% / {100*e[a+'.peak_err.median']['mean']:.1f}% | "
                     f"{100*e[b+'.rel_l2.median']['mean']:.1f}% / {100*e[b+'.peak_err.median']['mean']:.1f}% |")
    (ROOT / "results/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
