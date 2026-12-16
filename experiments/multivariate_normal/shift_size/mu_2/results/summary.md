# Multivariate normal prior shift: summary

Error vs the posterior under the true target prior N(2, I); n = 32 unlabeled target observations. `n/a`: the network returned non-finite draws.

## Posterior mean RMSE

| method | eta_hat mean | eta_hat RMSE | held-out | mu_obs=0 | mu_obs=5 | mu_obs=10 | mu_obs=15 | mu_obs=20 | mu_obs=30 | mu_obs=50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NPE | - | - | 1.15 | 0.96 | 2.07 | 4.22 | 6.37 | 8.40 | 12.11 | n/a |
| NPE + SC | - | - | 1.04 | 1.00 | 1.15 | 1.44 | 1.77 | 2.23 | 4.93 | 21.27 |
| NEB + NPE | 1.96 | 0.20 | 0.34 | 1.06 | 0.31 | 1.38 | 3.07 | 4.73 | 7.79 | 15.01 |
| NEB + NPE + SC | 1.96 | 0.20 | 0.25 | 1.02 | 0.21 | 0.36 | 1.05 | 2.27 | 5.14 | 13.68 |
| PEPA2 | 1.96 | 0.20 | 0.27 | 1.02 | 0.23 | 0.30 | 0.81 | 1.84 | 5.04 | 16.43 |
| Oracle-NEB + NPE + SC | 1.96 | 0.20 | 0.27 | 1.02 | 0.21 | 0.70 | 1.78 | 3.34 | 7.88 | 25.21 |

## Posterior SD RMSE

| method | eta_hat mean | eta_hat RMSE | held-out | mu_obs=0 | mu_obs=5 | mu_obs=10 | mu_obs=15 | mu_obs=20 | mu_obs=30 | mu_obs=50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NPE | - | - | 0.39 | 0.07 | 0.55 | 0.66 | 0.70 | 0.71 | 0.71 | n/a |
| NPE + SC | - | - | 0.05 | 0.08 | 0.10 | 0.22 | 0.45 | 0.77 | 1.58 | 3.98 |
| NEB + NPE | 1.96 | 0.20 | 0.21 | 0.08 | 0.38 | 0.56 | 0.61 | 0.67 | 0.79 | 1.98 |
| NEB + NPE + SC | 1.96 | 0.20 | 0.09 | 0.07 | 0.11 | 0.34 | 0.75 | 1.08 | 1.40 | 3.12 |
| PEPA2 | 1.96 | 0.20 | 0.09 | 0.06 | 0.13 | 0.32 | 0.73 | 1.05 | 1.47 | 3.18 |
| Oracle-NEB + NPE + SC | 1.96 | 0.20 | 0.09 | 0.06 | 0.11 | 0.34 | 0.72 | 0.98 | 1.52 | 3.37 |
