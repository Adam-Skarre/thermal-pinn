# Experiment log

This is the record of what was tried during development, in order, including
what did not work. All numbers in this file come from the **validation set**
(24 designs, seed 2001) or a single fixed design. The test sets were not
used for any of these decisions. Final results on the held-out test sets are in
the README.

Metrics: `rel_l2` = relative L2 error of the full temperature field, and
`peak_err` = relative error of the peak (junction) temperature. Medians are over
the designs.

---

## 0. Reference solver

* Method of manufactured solutions: observed order 2.0 on 16→32→64 grids.
* Discrete energy balance closes to round-off (< 1e-9 relative).
* Grid study on the real sharp source vs a 512² solution: at 128² the field
  error is < 0.1% and the peak error is < 0.07%, including the OOD case m²=400.
  **128² is the ground truth for every metric.**

## 1. First parametric runs failed (all ~75% field error)

Short runs (1500 steps) of the source-relative Fourier-feature model at four
Fourier scales gave 72–77% median field error. The first full-config run
started with a PDE loss of ~3×10⁷. The Fourier frequencies (2π·2/(4σ) ≈ 63
rad per unit length) were far too high for a source of width σ = 0.05, so the
second derivatives were huge from step 0.

**Action:** to separate "the PINN can't solve this PDE" from "the parametric
problem is hard", train on one fixed design (m²=10, source at the centre).

## 2. Single design: plain MLP fine, Fourier features broken

| model (2000 steps, fixed design) | rel_l2 | peak_err | Neumann loss |
|---|---|---|---|
| plain MLP, hard BC | 12.6% | 2.6% | 4.4e-3 |
| source-relative Fourier, hard BC | 162% | 37% | 2.5e-1 |

The Fourier model's boundary loss was ~50× higher. Hypothesis: **loss
imbalance**. The residual near the source scales like 1/(2πσ²) ≈ 64, so
boundary-condition errors cost the optimizer almost nothing.

## 3. The published loss-balancing rule backfired

Learning-rate annealing (Wang, Teng & Perdikaris 2021) sets
λ = max|∇L_pde| / mean|∇L_bc|. With a sharp source a few parameters carry
enormous residual gradients, so the max blows up:

| balancing | λ_Neumann after 2000 steps | rel_l2 (plain) |
|---|---|---|
| none | 1 | 12.6% |
| max/mean (2021) | **1.3×10⁷** | 184% |
| gradient L2-norm ratio (2023) | 571 | **3.9%** |

With max/mean the network satisfies the boundaries perfectly and ignores the
physics. The norm ratio is robust to a few outlier gradients. With it, the
fixed-design error drops 3× and the peak temperature is within 0.07%.
**Both variants are kept in the code. The ablation reports both.**

## 4. Parametric problem: error concentrates at weak convection

With norm balancing, 6000 steps, and source-aware sampling (half the points
Gaussian around the chip):

* plain encoding: rel_l2 14.2%, peak 2.4%
* source-relative encoding (no Fourier): rel_l2 14.8%, peak 2.6%. No benefit,
  so it was dropped.

The per-design breakdown showed the worst cases were all at **small m² with the
chip far from the cold edge** (peak errors 10–16%).

## 5. Two hypotheses for the weak-convection failure

**(a) Source-aware sampling starves the far field.** Switching to uniform
sampling: rel_l2 **14.2% → 7.3%**, peak 2.4% → 3.2%. *Confirmed.* Focusing
points on the chip had looked obviously right, but it hurt global accuracy.
Uniform sampling became the default.

**(b) A global mode is under-constrained, so add an energy-balance loss.**
Per design, penalize (Q_in − Q_convected − Q_cold_edge)². Result: rel_l2 got
*worse* (14.2% → 17.8%).

Checks before rejecting (b):

1. Does the trained model actually violate energy balance? Yes. The
   uniform-sampling model has up to 16% imbalance at m²≈1.6, and the sign tracks
   the mean-temperature bias. So the *diagnosis* was right.
2. Is the loss estimator buggy? No. On the same model it matches the solver
   quadrature to < 1% with < 1% Monte-Carlo noise.
3. So why didn't it help? With the Neumann conditions, the divergence theorem
   gives *imbalance = ∫ r dA*, the domain integral of the PDE residual. The
   residual MSE already contains that mean term. The error is dominated by
   residual **variance** around the moving source, which the network cannot
   represent. Extra weight on the mean conflicts with that and doesn't fix it.

This points to **capacity/representation** and **missing global information**.
The final ablation therefore adds a wider network (H) and a hybrid model with
16 solver solutions (K).

## Methodology notes

* Hyperparameters were chosen only on validation designs (seed 2001). The test
  seeds (1001–1003) were evaluated once per final configuration.
* Data-driven/hybrid training designs use seeds 500+ (disjoint from test).
* Every configuration in the final matrix keeps everything else fixed
  (steps, LR schedule, batch sizes), so differences are attributable.
