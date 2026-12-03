"""Pick the Fourier-feature scale on the VALIDATION set (short runs)."""
import json, sys
import torch
sys.path.insert(0, "src")
from thermal_pinn.models import build_model
from thermal_pinn.pinn import train_pinn
from thermal_pinn.evaluate import make_test_set, predict_fields, field_metrics, summarize

torch.set_num_threads(2)
val = make_test_set("validation")
out = {}
for scale in [0.25, 0.5, 1.0, 2.0]:
    cfg = dict(encoding="source_fourier", fourier_scale=scale, hard_bc=True, sampling="source_aware", steps=1500, seed=0)
    m = build_model(cfg)
    train_pinn(m, cfg, verbose=False)
    pred, _ = predict_fields(m, val["params"])
    s = summarize(field_metrics(pred, val["fields"]))
    out[scale] = {k: v["median"] for k, v in s.items()}
    print(scale, out[scale], flush=True)
json.dump(out, open("results/tune_fourier_scale.json", "w"), indent=1)
