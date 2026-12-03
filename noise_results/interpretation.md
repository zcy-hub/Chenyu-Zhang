# Alternative-noise experiment

These are new independent-data experiments, not replacements inferred from the original table entries.
All three noise types use the same combined-equation residual grid criterion as the main revision batch.
No exact-solution reconstruction error is used to select the regularization parameter.

| alpha | Noise | Relative source error mean +/- SD | Relative initial error mean +/- SD | beta median [min,max] | Boundary selections |
|---|---|---|---|---|---|
| 0.2 | correlated | 0.294 +/- 0.0542 | 0.1344 +/- 0.0204 | 2e-05 [2e-05,2e-05] | 0 |
| 0.2 | gaussian | 0.2106 +/- 0.00532 | 0.04693 +/- 0.0023 | 2e-05 [2e-05,2e-05] | 0 |
| 0.2 | uniform | 0.212 +/- 0.00628 | 0.04749 +/- 0.00321 | 2e-05 [2e-05,2e-05] | 0 |
| 0.8 | correlated | 0.07253 +/- 0.00872 | 0.05695 +/- 0.00779 | 6.31e-05 [6.31e-05,6.31e-05] | 0 |
| 0.8 | gaussian | 0.03262 +/- 0.0016 | 0.01701 +/- 0.0011 | 6.31e-05 [6.31e-05,6.31e-05] | 0 |
| 0.8 | uniform | 0.03305 +/- 0.00228 | 0.01707 +/- 0.000958 | 6.31e-05 [6.31e-05,6.31e-05] | 0 |

The errors above are measured after the parameter has been selected from the 101-point grid.
The comparisons use prescribed equal L2 amplitudes, not equal entrywise variances.
The trapezoidal norm equals the exact continuous L2 norm of the endpoint-zero Dirichlet sine interpolant through the grid values.
The exact continuous norm of the alternative piecewise-linear interpolant is also recorded as a discretization diagnostic; it is not used for normalization or selection.
The correlated directions are generated from independent normal sine coefficients multiplied by exp(-(n/15)^2), n=1,...,999, before norm normalization.
The observation directions are independent. Normalization makes entries dependent even for the Gaussian and uniform input draws.
This single-example check addresses dependence on noise structure in the tested regime; it does not establish field-data robustness or a nonlinear discrepancy convergence theorem.

At alpha=0.2, the mean relative f error ratios to Gaussian noise are 1.01 for uniform directions and 1.4 for correlated directions.
At alpha=0.2, the mean relative phi error ratios to Gaussian noise are 1.01 for uniform directions and 2.86 for correlated directions.
At alpha=0.8, the mean relative f error ratios to Gaussian noise are 1.01 for uniform directions and 2.22 for correlated directions.
At alpha=0.8, the mean relative phi error ratios to Gaussian noise are 1 for uniform directions and 3.35 for correlated directions.
