# Numerical output fields

Raw tables contain individual computations; summaries aggregate the grouping columns identified by each script. Standard deviations use `ddof=1`; they are sample SDs, not standard errors or confidence intervals. Fields below occur where relevant; not every study has every field.

| Field | Meaning |
|---|---|
| `alpha`, `example`, `rho` | Fractional order, prescribed profile and nonlinearity amplitude |
| `epsilon` | Relative observation-noise amplitude |
| `replicate`, `rep`, `seed` | Realization index (the producing script states whether it starts at zero) and explicit MT19937 seed |
| `method`, `parameter_rule` | Actual reconstruction method and selection policy |
| `beta` | Common selected/prescribed parameter, mu=eta=beta; it is NaN for the spectral-cutoff method |
| `cutoff` | Prescribed retained-mode count for the cutoff baseline |
| `p`, `E` | Source-class exponent and bound used for prescribed choices |
| `delta_absolute` | Maximum componentwise absolute measurement-noise norm |
| `delta_combined` | Root sum of squares of the two componentwise noise norms |
| `REL_f`, `REL_phi` | Relative source/initial-value L2 errors, evaluated after selection |
| `rhoF`, `rhoPhi` | Combined-equation residuals, not the fixed-data channel-norm sums of the lemmas |
| `data_residual` | Product L2 norm of state-observation differences |
| `iter`, `relative_change`, `converged` | Inverse fixed-point count, achieved modal-array relative change and stopping outcome |
| `seconds`, `search_seconds`, `forward_seconds` | Timings for the operation specified by the producing script |
| `score`, `selection_score` | Grid-search objective where saved |
| `failure_reason`, `failed_candidate_count` | Rejected-candidate reason or count where recorded by the producing study |
| `grid_boundary_count` | Number of selected first/last grid values within a summary group |
| `*_mean`, `*_sd` | Arithmetic mean and sample SD |
| `beta_median`, `beta_q25`, `beta_q75`, `beta_min`, `beta_max` | Parameter-spread statistics; a median can lie between two grid values |

## Main arrays and curves

Each `results/main_a*_ex*_arrays.npz` has 120 realizations: six amplitudes in the protocol order, then twenty realizations per amplitude. Its arrays are:

- `x`, `exact_f`, `exact_phi`, `exact_g`, `exact_h`: vectors on the 1,001-point inverse grid.
- `noisy_g`, `noisy_h`: shape `(120, 1001)`.
- `reconstructed_f`, `reconstructed_phi`: shape `(120, 3, 1001)`.
- `methods`: the three entries `component`, `ignore_nonlinearity`, `spectral_cutoff` in the second-axis order above.
- `metadata`: shape `(120, 3)`, with columns relative amplitude, one-based replicate, and integer seed.

`main_first_realization_grid_curves.csv` contains all 101 candidates for the first replicate of each setting, not the full 720-search history. Selected parameters and run-level results are saved for every realization.

## Rate and resolution files

`rate_raw.csv` is the original broad-interval prescribed-rule test. `rate_asymptotic_raw.csv` is the later, explicitly exploratory low-noise addendum. Both retain every run, including nonmonotone or large errors. `rate_raw_coefficients.csv` has columns 0,1,2 for alpha, relative amplitude and one-based replicate; columns 3-102 are the 100 source coefficients and columns 103-202 are the 100 initial-value coefficients.

`rate_resolution_checks.csv` compares fine and finer observation solves at rho=1e-4. `supplemental_results/resolution_checks.csv` does the same at rho=0.01. Refinement differences are diagnostics, not rigorous upper bounds for the unknown continuum discretization error. Low-noise slopes should be interpreted with these scales in view.

`mms_forward_convergence.csv` contains final-time and maximum temporal L2 errors, with orders from successive time-step halving.

## Alternative noise

`noise_results/noise_raw.csv` contains 120 selected reconstructions: two orders, three structures, twenty realizations. Per-case diagnostic tables retain all 101 candidates for each realization. NPZ files retain the noisy data and selected reconstructions in matching replicate order.

`*_target_noise_L2` is the prescribed norm, `*_achieved_noise_L2` is the trapezoidal norm, and `*_sine_interpolant_noise_L2` is the same norm computed using the sine-interpolant Parseval identity. `*_piecewise_linear_noise_L2` is a distinct interpolation diagnostic and is not the normalization norm.

Smooth correlated directions are generated from independent normal sine coefficients multiplied by `exp(-(n/15)^2)`, with n=1,...,999, then synthesized and normalized. Each observation receives an independent direction.

## Sensitivity and metadata

`sensitivity_*` files describe the separately pilot-selected, subsequently fixed-parameter tests used for the controlled sweeps. The pilot seed, chosen parameter, and reporting seeds are in the corresponding manifest. Other initial sweep files are retained transparently and must not be confused with that policy.

Manifests and completion reports record configurations and actual counts. `package_manifest.json` is an inventory with SHA-256 hashes and packaging checks. The repository URL identifies the code location; an archive DOI remains pending.
