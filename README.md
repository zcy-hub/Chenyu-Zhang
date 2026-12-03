# Reproducibility code and completed revision experiments

Spectral solvers and saved numerical experiments for *Tikhonov Regularization for Simultaneous Identification of the Initial Value and Source Term in a Nonlinear Time-Fractional Advection-Dispersion Equation on a Bounded Interval*, by Chenyu Zhang.

Repository: [zcy-hub/Chenyu-Zhang](https://github.com/zcy-hub/Chenyu-Zhang). This package is the completed computational snapshot, version 0.1.0, prepared on 2026-12-03. The repository URL is not a persistent archive identifier. **No archive DOI has been assigned.**

## Licenses and attribution

- Source code and accompanying software documentation: **MIT**, in `LICENSE`.
- Numerical datasets, saved run records, tables, and generated figures: **CC BY 4.0**, in `DATA_LICENSE.md`.
- Third-party Python dependencies remain under their own licenses; no dependency binaries or third-party MATLAB source are bundled.

Please cite Chenyu Zhang, this software title, version 0.1.0, the repository URL, and the particular data or figure used. Indicate modifications. `CITATION.cff` provides software citation metadata. An archive DOI can be added when a persistent release is actually deposited.

## What was run

The supplied results are actual saved computations, not proposed experiments or replacements for the original single-run values by invented statistics:

| Study | Completed runs and outputs |
|---|---|
| Main independent-data reconstruction | 3 examples x 2 orders x 6 noise amplitudes x 20 realizations = 720 paired noisy datasets; componentwise, ignored-nonlinearity and spectral-cutoff procedures give 2,160 reconstruction records |
| Prescribed a priori rule | Example 1, both orders, 6 amplitudes, 20 realizations: 240 records at rho=1e-4 |
| Exploratory low-noise addendum | Separate 240 records after the broad-noise pilot; retained alongside, not in place of, the original interval |
| Componentwise/joint comparison | Example 1, both orders, 3 amplitudes, 20 paired realizations and 2 methods: 240 records |
| Manufactured forward solution | Both orders and 5 temporal resolutions: 10 convergence measurements |
| Alternative noise | Gaussian, uniform and smooth correlated directions, both orders and 20 realizations: 120 selected reconstructions |
| Further controls | Independent grid refinement, paired same-grid controls, residual/spectral diagnostics, and pilot-controlled nonlinearity/time-ratio sensitivity are included in `supplemental_results/` |

The main amplitudes are 0.01, 0.005, 0.001, 0.0001, 0.00001 and 0.000001. Main raw records, group summaries, noise/reconstruction arrays, and figures are in `results/`. Every main group has 20 realizations; all selected main fixed points converged in at most four iterations and none selected an endpoint of the parameter grid. See `results/completion_audit.json` rather than inferring these facts from a plotted curve.

## Environment

The tested environment is Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.2 and Matplotlib 3.9.2. Versions are pinned in `requirements.txt`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

On POSIX systems use `.venv/bin/python`. Use this environment's Python for the commands below, or activate it first. The scripts use a noninteractive plotting backend and set common BLAS thread limits to one unless those variables are already set. Numerical results and elapsed timings can vary with hardware or software versions. The historical MATLAB program is not required.

## Run and validate

Run these from the package directory:

```sh
python validate_core.py
python constants_certificate.py
python constants_table.py
python run_revision.py --stage mms
python run_revision.py --stage rate
python run_revision.py --stage main
python run_revision.py --stage comparison
python run_asymptotic_diagnostic.py
python rate_resolution_control.py
python supplemental_sweeps.py
python sensitivity_fixed_beta.py
python resolution_control.py
python noise_models.py --repetitions 20
python plot_supplemental.py
```

`run_revision.py --stage all` runs its four stages in sequence. The main and noise-model programs can reuse completed case files, so use a fresh working copy without saved result directories for a full rerun. Do not mix case files from changed configurations. Cached kernels in `cache/` and `kernel_cache/` are regenerated automatically and are not part of the archive.

| Script | Purpose and primary outputs |
|---|---|
| `revision_core.py` | Shared sine transforms, OPC evaluator, causal forward solver, nonlinear inversions and grid selectors |
| `validate_core.py` | Evaluator, transform, convolution and linear-inverse checks in `validation/` |
| `constants_certificate.py` | Continuous-spectrum sufficient bounds with outward-rounded Decimal calculations; `effective_constants.json` |
| `constants_table.py` | Readable CSV and TeX tables derived from those constants |
| `run_revision.py` | Manufactured forward test, broad a priori test, full replicated main study and common-rule joint comparison; `results/` |
| `run_asymptotic_diagnostic.py` | Clearly identified exploratory low-noise filter-bias diagnostic; `results/rate_asymptotic_*` |
| `rate_resolution_control.py` | Additional forward-resolution differences at the rate experiment's nonlinearity amplitude |
| `supplemental_sweeps.py` | Initial sweeps plus residual and spectral diagnostics; `supplemental_results/` |
| `sensitivity_fixed_beta.py` | Controlled sweeps holding a separately pilot-selected parameter fixed |
| `resolution_control.py` | 400/640/4001 versus 800/1280/8001 forward resolution, and paired same-grid controls |
| `noise_models.py` | Matched-norm Gaussian, uniform and correlated noise, including full per-case search diagnostics |
| `plot_supplemental.py` | Figures regenerated from the saved supplemental records |

The validation checks use the alpha=1/2 complementary-error-function identity, independently integrated positive-real-axis representations at alpha=0.2 and 0.8, DST round trips, agreement of causal and FFT discrete memory, and noiseless linear inversions. These are numerical consistency checks, not a uniform floating-point certificate for all arguments or a proof of every analytical assumption.

## Numerical protocol

The inversion grid has 100 modes, 80 time cells and 1,001 spatial points. Independent synthetic observations use 400 modes, 640 cells and 4,001 points, then are restricted to the nested observation grid. Further controls use 800 modes, 1,280 cells and 8,001 points. These refinement differences measure resolution sensitivity and are not rigorous error upper bounds.

The forward method is causal left-endpoint product integration of the modal mild equation, not an L1 finite-difference formula for the Caputo derivative. The inverse state iteration starts from zero for each candidate, uses no relaxation, and stops at a relative modal-array change below 1e-9 or 60 iterations. The modal norm equals the state-grid Euclidean norm up to a constant factor; the machine-precision safeguard is negligible after initialization. Grid candidates that fail to converge are rejected; they are flagged in returned search diagnostics, and a fully failed search raises an error.

`ml_negative` is an independently written negative-real-axis specialization of Garrappa's optimal parabolic contour method, DOI [10.1137/140971191](https://doi.org/10.1137/140971191), for 0<alpha<1 and beta=gamma=1. There is no fallback or value clipping. See `NOTICE.md`.

Random draws use NumPy MT19937, with seeds saved in the run records. Equal integer seeds do not imply MATLAB-compatible normal draws. The two observations receive independent directions. Endpoints are zeroed and directions are normalized in the composite-trapezoidal L2 norm. For endpoint-zero vectors this is also the continuous L2 norm of the corresponding Dirichlet sine interpolant. The alternative-noise files separately record the piecewise-linear interpolant norm; that is not the normalization norm.

Main and alternative-noise selections use the combined-equation residual heuristic on 101 logarithmic values from 1e-12 to 1e-2, with target multiplier 1.2. The joint comparison instead gives both methods the same full-observation-residual rule and lets each select its own parameter. Exact reconstruction errors are evaluated after selection and never enter a search score. A fixed-state joint modal step is not asserted to minimize the full nonlinear Tikhonov functional.

The omitted-nonlinearity baseline uses the selected componentwise parameter. The spectral cutoff uses the preset source-class formula stated in the manifest and scripts. In particular, the third source profile is retained with its nonzero endpoint traces; it is not silently changed to claim arbitrary spectral smoothness.

## Interpreting the outputs

The broad a priori interval includes conservative overregularization and nonmonotone source errors at alpha=0.2. Those observations remain in `rate_raw.csv`. The exploratory low-noise extension is saved separately and explicitly labeled. At very small measurement noise, independently measured data-resolution differences can be larger than the noise. Near-2/3 low-noise slopes therefore diagnose discretized filter bias; they do not independently validate the continuous-noise convergence theorem.

The main rho=0.01 reconstructions are empirical: the available sufficient continuous smallness bounds do not certify that amplitude. The rho=1e-4 rate test is in the certified sufficient range. Discrete iteration convergence alone is not a replacement for a continuous certificate. No nonlinear a posteriori rate theorem, universal filter superiority, or arbitrary-noise robustness is inferred from these experiments.

Raw CSV files contain run-level values; summary standard deviations are sample SDs, not standard errors or confidence intervals. The six main NPZ files retain all main noisy observations and reconstructed profiles. Some rate and sensitivity studies retain seeds, coefficients or metrics rather than every full space-time state. Representative main search curves are saved for the first replicate of each setting; the alternative-noise study saves all grid candidates. `DATA_DICTIONARY.md` gives array dimensions and field meanings.

The package documents new revision runs and does not retroactively certify the original manuscript's seeds or iteration histories. Timing columns represent the operations specified by each producing script; search time includes all candidates but excludes kernel and data generation. They are not equal-cost scalability benchmarks.

## Package boundaries

The explicit package allowlist excludes manuscript and reviewer snapshots, machine/account identifiers, local absolute paths, MathWorks state, MATLAB preferences, private-key files, caches and unlicensed vendor MATLAB code. Dependencies and research articles are not redistributed. `package_manifest.json` contains a file inventory, sizes, SHA-256 digests, and the packaging scan outcome; it is not a DOI or a numerical proof.

