#!/usr/bin/env bash
# Runs the full experiment matrix, JOBS at a time (default 2).
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-2}
python - <<'PY' | xargs -P "$JOBS" -L 1 python scripts/run_experiment.py
import yaml
s = yaml.safe_load(open("configs/experiments.yaml"))
for name, r in s["runs"].items():
    for seed in r.get("seeds", s["defaults"]["seeds"]):
        print(name, seed)
PY
