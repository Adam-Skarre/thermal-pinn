# thermal-pinn

**A parametric physics-informed neural surrogate for heat-spreader thermal design, verified against a second-order finite-difference solver, with a controlled ablation, out-of-distribution tests, and an honest record of what did not work.**

![tests](https://github.com/Adam-Skarre/thermal-pinn/actions/workflows/ci.yml/badge.svg)

One network predicts the full steady temperature field of a heat-spreader plate for *any* design in a 3-parameter space: convection strength and the chip's (x, y) position. It is trained mostly or entirely from the governing PDE, without solver data. Every result is checked against an independently verified numerical solver on held-out designs.

![fields](results/figures/fields.png)

---

## The problem

A thin plate (the base of a heat sink) carries a chip modeled as a sharp Gaussian heat source of width σ = 0.05. The left edge is clamped to a cold plate, the other edges are insulated, and the faces lose heat by convection (fin approximation). Non-dimensionally, on the unit square:

```
∇²θ − m² θ + q(x, y; x₀, y₀) = 0
θ = 0 on x = 0          ∂θ/∂n = 0 on the other three edges
```

| Design parameter | Meaning | Training range |
|---|---|---|
| m² = 2hL²/(kt) | convection vs. in-plane conduction | 1 – 100 (log-uniform) |
| (x₀, y₀) | chip position | [0.25, 0.75]² |

The engineering quantity that matters is the **peak (junction) temperature**, so it is reported alongside whole-field error.

## Ground truth you can trust

`src/thermal_pinn/fdm.py` is a vertex-centred second-order FD solver (sparse direct solve, ghost-node Neumann closure). It is verified three ways (`tests/test_fdm.py`):

* **Manufactured solution:** observed order 2.000 (`results/figures/solver_convergence.png`)
* **Discrete energy balance:** heat in = convected + conducted out, to < 10⁻⁹
* **Grid independence** on the real sharp source: at 128², error vs. 512² is < 0.1% (field) and < 0.07% (peak), including the out-of-distribution m² = 400

## Results (held-out test designs)

64 in-distribution test designs plus two out-of-distribution (OOD) sets. Errors are medians over designs; ranges in brackets are across training seeds. Every run uses the same budget: 6000 Adam steps, 2048 collocation points per step, on CPU.

![ablation](results/figures/ablation.png)

| Configuration | Field error (median) | Field error (p90) | Peak-T error (median) | Peak-T error (p90) |
|---|---|---|---|---|
| A. Vanilla PINN (soft BCs, equal weights) | 44.1% | 63.3% | 8.7% | 32.5% |
| B. + hard Dirichlet constraint | 38.3% | 52.5% | 11.6% | 26.7% |
| **C. + gradient-norm loss balancing** | **8.1%** (7.0–9.2) | 15.3% | **2.5%** | 9.0% |
| D. C, but with max/mean balancing (2021 rule) | 84.3% | 89.5% | 90.6% | 92.7% |
| E. C, with source-aware sampling | 13.4% | 22.7% | 2.7% | 10.5% |
| F. C, with RAD adaptive sampling | 8.5% | 15.3% | 2.0% | 8.3% |
| G. C + energy-balance loss | 8.9% | 17.0% | 3.1% | 8.1% |
| **H. C, wider network (5×128)** | **5.3%** | 10.1% | **1.5%** | 6.2% |
| I. Data-only MLP, 16 solver solutions | 8.0% | 26.5% | 2.5% | 9.3% |
| J. Data-only MLP, 64 solver solutions | **2.9%** | 10.9% | 1.9% | 7.0% |
| **K. Hybrid: C + 16 solver solutions** | 5.9% | 10.4% | 1.7% | **4.5%** |

Full tables, including OOD and seed ranges: [`results/summary.md`](results/summary.md).

### What the ablation shows

1. **Loss balancing is the single biggest lever**: field error drops 44% → 8% and peak error 8.7% → 2.5%. Which balancing rule you use matters a lot. The widely used max/mean rule (D) drives the boundary weight to ~10⁷, so the network satisfies the boundaries and ignores the physics. The sharp source produces a few enormous parameter gradients that dominate a `max`. The gradient-L2-norm ratio is robust to them. ![weights](results/figures/balancing_weights.png)
2. **Intuitive "smart" sampling hurt.** Concentrating points around the chip (E) seemed obviously right, but it starved the far field and increased error by ~65%. Residual-adaptive sampling (RAD, F) was within seed noise of plain uniform sampling here.
3. **The remaining error is a capacity/global-information problem, not a missing constraint.** It concentrates at weak convection (see below). An explicit energy-conservation loss (G) did not help. A 5× larger network (H) and 16 solver solutions (K) both did.
4. **Physics vs. data is a real trade-off, not a slogan.** With 64 solver solutions, a plain data-fit MLP (J) has the best *median* field accuracy, and on a cheap 2D problem it trains in ~30 s. With the same 16 solutions, adding physics (K vs. I) cuts the p90 field error from 26.5% to 10.4% and gives the best worst-case peak-temperature error of any model (p90 4.5%). Physics buys data efficiency and tail robustness, not median accuracy.

### Where the error lives

![error vs m2](results/figures/error_vs_m2.png)

The hardest designs have **weak convection (small m²) with the chip far from the cold edge**. Nearly all heat must cross the whole plate to the cold edge, and the field error is a smooth global offset (top-right panel of the field figure). The local PDE residual penalizes a smooth error *e* only through ∇²e − m²e, which is small when m² is small. Meanwhile, residuals near the source scale like 1/σ² ≈ 64. The optimizer therefore spends its capacity on the source.

**Why the energy loss failed (and why that's expected):** with these boundary conditions, the divergence theorem makes the global energy imbalance *exactly* ∫ r dA, the domain integral of the PDE residual. The residual MSE already contains it. The trained model does violate energy balance by up to 16% at small m², so the diagnosis was right. The cure is not another loss term, because the bottleneck is fitting the residual *variance* around a moving sharp source. The full investigation, including a check that the energy estimator matches the solver to < 1%, is in [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

### Out-of-distribution: an honest limit

| | strong convection m² ∈ [100, 400]: field / peak | chip near edges: field / peak |
|---|---|---|
| C. balanced PINN | 27.3% / 7.7% | 29.5% / 19.6% |
| F. RAD PINN | 35.7% / **3.2%** | 24.6% / 10.5% |
| H. wide PINN | 27.3% / 5.1% | 24.1% / 18.3% |
| J. data-only, 64 solutions | 41.9% / 10.7% | 23.9% / 21.6% |
| K. hybrid | 41.6% / 4.9% | 29.7% / 17.9% |

**No model extrapolates reliably** (24–42% field error). Physics-trained models extrapolate peak temperature in m² somewhat better than pure data fits (3–8% vs. 8–11%). A source near an insulated edge, outside the training box, breaks everything. Treat this surrogate as an interpolator inside its training box.

## Using it as a design tool, and catching it when it is wrong

Because the surrogate is differentiable, chip placement can be optimized by gradient descent on a smooth peak temperature (`scripts/design_optimization.py`, physics-only model H). Every answer was **re-checked with the solver**:

| m² | Surrogate's choice → true peak | True optimum (121-solve sweep) | Gap |
|---|---|---|---|
| 2 | (0.25, 0.25) → 0.382 | (0.25, 0.50) → 0.356 | 7.2% |
| 20 | (0.25, 0.25) → 0.252 | (0.25, 0.50) → 0.243 | 3.4% |
| 80 | (0.25, 0.25) → 0.160 | (0.25, 0.55) → 0.159 | 0.7% |

The surrogate learned the dominant physics: move the chip next to the cold edge. At m² = 2 that still captures 92% of the possible improvement over the worst placement. But it picked the **corner instead of the edge midpoint**. It underpredicts the corner's peak by ~10% (0.346 vs. 0.382). The corner is the edge of the training box and the hardest geometry, since heat reflects off two insulated walls. **The optimizer was drawn to exactly where the model is least accurate.** This is the classic failure of surrogate-based optimization. The practical rule: never ship a surrogate optimum without a solver check (or a trust region).

Speed: 6.5 ms per full 129² field vs. ~46 ms for the FD solve (~7×). For a 2D linear problem the solver is already cheap. The value of the surrogate here is differentiability and the method, which pays off for 3D conjugate heat transfer, where one CFD solve takes minutes to hours.

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q                                   # 11 tests: solver verification + PINN correctness
JOBS=2 ./scripts/run_all.sh                 # full matrix, ~1 h on 2 CPU cores
python scripts/aggregate.py
python scripts/make_figures.py K_hybrid_16_s0
python scripts/design_optimization.py H_wide_s0
```

Trained checkpoints and per-design metrics for every run are in `results/`.

## Layout

```
src/thermal_pinn/
  problem.py     PDE, parameter boxes, heat source
  fdm.py         verified finite-difference reference solver
  models.py      MLP surrogate, hard-BC wrapper, encodings
  pinn.py        residuals, sampling (uniform/source-aware/RAD), loss balancing, energy loss, training
  evaluate.py    test sets, metrics (field L2, peak temperature, hot-spot location)
scripts/         experiments, aggregation, figures, design optimization
configs/         the experiment matrix (one YAML)
docs/EXPERIMENT_LOG.md   development decisions and negative results
```

## Methodology

* Hyperparameters were chosen on a separate **validation** set (seed 2001). The test sets (seeds 1001–1003) were used once, for the final matrix.
* Solver training data for data/hybrid models uses disjoint seeds.
* Ablation steps change one thing at a time under an identical compute budget.
* Seeds: 2 per main configuration, 1 for confirmed-negative variants (D, E, G).

## Limitations and next steps

* 2D, linear, steady problem. The natural next step is a nonlinear k(T), or 3D conjugate heat transfer where solver cost justifies a surrogate.
* Two seeds per configuration. Differences smaller than the seed range (e.g. F vs. C) should not be over-read.
* OOD accuracy is poor. Possible remedies: a wider training box, a residual-based trust estimate at query time, or transfer learning with a handful of solver solves.
* CPU-only budget (≈3 min per run). Longer training and L-BFGS refinement would lower all PINN numbers.

## References

* Raissi, Perdikaris & Karniadakis (2019), *Physics-informed neural networks*, J. Comput. Phys.
* Wang, Teng & Perdikaris (2021), *Understanding and mitigating gradient flow pathologies in PINNs*, SIAM J. Sci. Comput.
* Wang, Sankaran, Wang & Perdikaris (2023), *An expert's guide to training physics-informed neural networks*, arXiv:2308.08468
* Wu, Zhu, Tan, Kartha & Lu (2023), *A comprehensive study of non-adaptive and residual-based adaptive sampling for PINNs*, CMAME
* Lu, Pestourie, Yao, Wang, Verdugo & Johnson (2021), *Physics-informed neural networks with hard constraints for inverse design*, SIAM J. Sci. Comput.

## License

MIT. © 2026 Adam J. Skarre
