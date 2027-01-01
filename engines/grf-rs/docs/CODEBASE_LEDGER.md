# Codebase ledger

## Local verification on 2026-12-31

`./scripts/verify.sh` ran on an Apple M4. Formatting, strict Clippy, 16 Rust release tests, the R bridge, binary and tabular CLI checks, independent estimator comparisons and both four-engine parity gates passed. No hosted workflows. The [measurement receipt](../benchmarks/results.json) pins the measured environment, data, samples and output hashes. Subsequent local runs write into `target/` by default.

| Component | Responsibilities and checks |
|---|---|
| `data/` | Frozen SIPP and FF49 extracts. [Manifest](../data/MANIFEST.md) records the staging paths, public sources, vintage, units and hashes. |
| `grf-core/src/lib.rs` | Borrowed finite column-major matrices. Construct with `Matrix::new`. |
| `forest.rs` | Seeded cluster sampling without replacement, disjoint structure and estimation sets, pruning of empty honest children, deterministic Rayon tree order. Four-lane scalar search tested against exhaustive cuts including ties and short tails. Vector splits reuse matrix workspace. |
| `model.rs` | Cluster-OOB centering, cached scalar leaf moments, 256-query blocks, pivoted multi-arm solves, compensated quantile accumulation, survival augmentation, forest weights, IV diagnostics and cluster IJ. Tests compare cached and direct estimates and explicit inclusion covariances. |
| `evaluation.rs` | Outer folds hold entire clusters out of nuisance and CATE fitting. A perturbation test checks that changing a held-out outcome leaves predictions for its cluster unchanged. |
| `stats.rs` | AIPW scores and average effect, pivoted QR projection with minimum-norm coefficients, calibration, fractional ties and rank influence functions. Reject zero rank, saturated designs and singular leverage adjustments. |
| `policy.rs` | DR action rewards and exact axis-aligned policy search. Exhaustive small examples check regret bounds and tied cuts. |
| `ffi.rs`, `bindings/` | Shared nine-parameter ABI with operations 0–12. R and Python enforce column-major doubles. The binary CLI borrows immutable mapped files. |
| `grf-cli/src/table.rs` | CSV, JSON and gzip input, selected-column complete cases, explicit drop counts, two-fold analysis and JSON diagnostics. Tests include malformed values, missing fields, duplicated predictors and arbitrary cluster IDs. |
| `benchmarks/check.py`, `check.R` | R/Python/CLI identity on ToothGrowth, known causal, IV, survival and multi-arm contrasts, SciPy quadrature and perturbation checks for RATE, statsmodels sandwich and calibration checks, direct cluster-block adjustments, bootstrap reproducibility and a real-data AIPW residual identity. |
| `grf-cli/src/bin/kernel.rs`, `benchmarks/reference.c`, `time.R` | Native timers for the scalar split search, matched NumPy and R calculations, separate CRAN forest timing. Nine samples after three warmups. No subprocess launch time in the measurements. |

## Scope of evidence

The old benchmark repeatedly sampled neighborhoods from 60 observations. The replacement measures the actual split search on 320 SIPP feature searches and 1,323 industry-year groups. The latter cover 330,603 lagged industry-days. Both deterministic workloads had zero maximum absolute error and zero checksum difference across Rust, Clang, R and NumPy. The forest comparison uses shared nuisance inputs and includes fitting and predicting, with different randomization and split rules. See the [README](../README.md) for timings and interpretation.

Raw IJ holds nuisance fits fixed and can be inflated by Monte Carlo error. Its inclusion scan still costs O(trees × sampled clusters) per scalar SE. The wild bootstrap conditions on the design and supplied scores. RATE uncertainty conditions on the ranking rule. The cross-fit does not correct survey selection, missingness or unmeasured confounding. Survival nuisance functions remain caller inputs. Quantile SEs and weak-instrument robust confidence sets are unavailable. The tests establish identities on specific inputs and do not establish general interval coverage.
