# Multivariate normal prior shift: summary

Error vs the posterior under the true target prior N(5, I); n = 32 unlabeled target observations. `n/a`: the network returned non-finite draws.

## Posterior mean RMSE

| method | eta_hat mean | eta_hat RMSE | held-out | mu_obs=0 | mu_obs=5 | mu_obs=10 | mu_obs=15 | mu_obs=20 | mu_obs=30 | mu_obs=50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NPE | - | - | 3.65 | 2.46 | 3.55 | 5.71 | 7.86 | 9.89 | 13.59 | n/a |
| NPE + SC | - | - | 2.51 | 2.49 | 2.49 | 2.68 | 2.73 | 2.41 | 1.42 | 8.77 |
| NEB + NPE | 4.96 | 0.20 | 0.30 | 2.54 | 0.23 | 0.99 | 2.50 | 4.69 | 9.82 | 22.63 |
| NEB + NPE + SC | 4.96 | 0.20 | 0.22 | 2.53 | 0.23 | 0.82 | 2.03 | 3.56 | 7.06 | 13.40 |
| PEPA2 | 4.96 | 0.20 | 0.22 | 2.53 | 0.25 | 0.75 | 1.97 | 3.64 | 7.20 | 12.70 |
| Oracle-NEB + NPE + SC | 4.96 | 0.20 | 0.22 | 2.52 | 0.22 | 0.74 | 1.78 | 2.98 | 5.30 | 9.09 |

## Posterior SD RMSE

| method | eta_hat mean | eta_hat RMSE | held-out | mu_obs=0 | mu_obs=5 | mu_obs=10 | mu_obs=15 | mu_obs=20 | mu_obs=30 | mu_obs=50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NPE | - | - | 0.58 | 0.08 | 0.55 | 0.65 | 0.70 | 0.71 | 0.71 | n/a |
| NPE + SC | - | - | 0.03 | 0.08 | 0.03 | 0.06 | 0.24 | 0.42 | 0.79 | 1.81 |
| NEB + NPE | 4.96 | 0.20 | 0.15 | 0.09 | 0.08 | 0.19 | 0.54 | 0.87 | 1.60 | 3.04 |
| NEB + NPE + SC | 4.96 | 0.20 | 0.06 | 0.06 | 0.02 | 0.13 | 0.47 | 0.81 | 1.49 | 1.59 |
| PEPA2 | 4.96 | 0.20 | 0.06 | 0.06 | 0.02 | 0.16 | 0.53 | 0.91 | 1.28 | 1.06 |
| Oracle-NEB + NPE + SC | 4.96 | 0.20 | 0.05 | 0.05 | 0.02 | 0.13 | 0.40 | 0.67 | 1.30 | 1.40 |
