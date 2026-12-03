| Configuration | seeds | Field error, median | Field error, p90 | Peak-T error, median | Peak-T error, p90 |
|---|---|---|---|---|---|
| A. Vanilla PINN (soft BCs, equal weights) | 2 | 44.1% (41.9–46.4) | 63.3% (61.7–64.9) | 8.7% (8.1–9.3) | 32.5% (31.8–33.2) |
| B. + hard Dirichlet constraint | 2 | 38.3% (38.2–38.3) | 52.5% (51.5–53.4) | 11.6% (11.5–11.6) | 26.7% (26.4–27.1) |
| C. + grad-norm loss balancing | 2 | 8.1% (7.0–9.2) | 15.3% (11.4–19.2) | 2.5% (1.8–3.1) | 9.0% (6.8–11.3) |
| D. C with max/mean balancing (2021 rule) | 1 | 84.3% | 89.5% | 90.6% | 92.7% |
| E. C with source-aware sampling | 1 | 13.4% | 22.7% | 2.7% | 10.5% |
| F. C with RAD adaptive sampling | 2 | 8.5% (8.2–8.8) | 15.3% (14.7–15.8) | 2.0% (1.7–2.3) | 8.3% (7.1–9.5) |
| G. C + energy-balance loss | 1 | 8.9% | 17.0% | 3.1% | 8.1% |
| H. C with wider net (5x128) | 2 | 5.3% (5.1–5.4) | 10.1% (9.6–10.6) | 1.5% (1.4–1.6) | 6.2% (6.1–6.2) |
| I. Data-only MLP, 16 solver solutions | 2 | 8.0% (7.1–8.9) | 26.5% (15.7–37.4) | 2.5% (1.8–3.3) | 9.3% (8.4–10.2) |
| J. Data-only MLP, 64 solver solutions | 2 | 2.9% (2.6–3.3) | 10.9% (10.3–11.5) | 1.9% (1.6–2.3) | 7.0% (6.7–7.2) |
| K. Hybrid: C + 16 solver solutions | 2 | 5.9% (4.8–7.1) | 10.4% (10.1–10.7) | 1.7% (1.5–2.0) | 4.5% (3.7–5.3) |

| Configuration | OOD strong convection: field / peak | OOD source near edge: field / peak |
|---|---|---|
| A. Vanilla PINN (soft BCs, equal weights) | 33.5% / 2.9% | 44.2% / 10.2% |
| B. + hard Dirichlet constraint | 37.1% / 2.6% | 29.1% / 20.6% |
| C. + grad-norm loss balancing | 27.3% / 7.7% | 29.5% / 19.6% |
| D. C with max/mean balancing (2021 rule) | 115.2% / 80.9% | 85.9% / 88.7% |
| E. C with source-aware sampling | 68.9% / 3.1% | 26.3% / 10.6% |
| F. C with RAD adaptive sampling | 35.7% / 3.2% | 24.6% / 10.5% |
| G. C + energy-balance loss | 31.2% / 6.4% | 41.2% / 22.6% |
| H. C with wider net (5x128) | 27.3% / 5.1% | 24.1% / 18.3% |
| I. Data-only MLP, 16 solver solutions | 82.5% / 7.9% | 60.4% / 24.5% |
| J. Data-only MLP, 64 solver solutions | 41.9% / 10.7% | 23.9% / 21.6% |
| K. Hybrid: C + 16 solver solutions | 41.6% / 4.9% | 29.7% / 17.9% |
