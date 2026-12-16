# Multivariate normal prior shift: summary

Error vs the posterior under the true target prior N(10, I); n = 32 unlabeled target observations. `n/a`: the network returned non-finite draws.

## Posterior mean RMSE

| method | eta_hat mean | eta_hat RMSE | held-out | mu_obs=0 | mu_obs=5 | mu_obs=10 | mu_obs=15 | mu_obs=20 | mu_obs=30 | mu_obs=50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NPE | - | - | 8.27 | 4.97 | 6.04 | 8.20 | 10.34 | 12.37 | 16.06 | n/a |
| NPE + SC | - | - | 5.01 | 4.96 | 4.99 | 5.01 | 5.02 | 4.80 | 3.70 | 2.72 |
| NEB + NPE | 9.96 | 0.20 | 0.44 | 5.03 | 2.93 | 0.58 | 1.82 | 5.06 | 14.08 | 44.07 |
| NEB + NPE + SC | 9.96 | 0.20 | 0.23 | 4.97 | 2.07 | 0.21 | 1.46 | 3.33 | 7.77 | 19.55 |
| PEPA2 | 9.96 | 0.20 | 0.21 | 4.98 | 1.99 | 0.18 | 1.39 | 3.10 | 7.01 | 17.61 |
| Oracle-NEB + NPE + SC | 9.96 | 0.20 | 0.21 | 5.02 | 2.00 | 0.18 | 1.46 | 3.23 | 7.31 | 17.86 |

## Posterior SD RMSE

| method | eta_hat mean | eta_hat RMSE | held-out | mu_obs=0 | mu_obs=5 | mu_obs=10 | mu_obs=15 | mu_obs=20 | mu_obs=30 | mu_obs=50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NPE | - | - | 0.66 | 0.07 | 0.55 | 0.65 | 0.70 | 0.71 | 0.71 | n/a |
| NPE + SC | - | - | 0.02 | 0.09 | 0.04 | 0.01 | 0.07 | 0.15 | 0.42 | 0.89 |
| NEB + NPE | 9.96 | 0.20 | 0.09 | 0.09 | 0.38 | 0.08 | 0.31 | 0.67 | 1.70 | 5.42 |
| NEB + NPE + SC | 9.96 | 0.20 | 0.03 | 0.03 | 0.24 | 0.02 | 0.07 | 0.23 | 0.65 | 1.01 |
| PEPA2 | 9.96 | 0.20 | 0.02 | 0.03 | 0.23 | 0.01 | 0.05 | 0.11 | 0.20 | 0.46 |
| Oracle-NEB + NPE + SC | 9.96 | 0.20 | 0.02 | 0.03 | 0.23 | 0.01 | 0.05 | 0.19 | 0.52 | 0.40 |
