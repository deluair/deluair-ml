# Codebase ledger

## 2026-12-30 | Initial local release

| Module | Contract |
| --- | --- |
| `crates/fmincon-core/src/lib.rs` | Shared options, status, bounds and solution metrics. Default tolerance 1e-8 and 200 iterations. |
| `nlp.rs` | Infeasible-start primal-dual steps and line-search SQP. Fixed variables become equalities. Exact, BFGS and SR1 models receive diagonal regularization when needed. |
| `qp.rs` | Active-set blocking and multiplier deletion, interior projection, predictor-corrector and linear fits. SQP reuses the working set and numerical buffers. Dual order is linear rows, lower bounds, upper bounds. |
| `least.rs` | Scaled Givens QR with a reused triangular factor. Reflective trust region and projected LM. Stationarity alone cannot certify a root. |
| `linalg.rs` | Two-column pivoted elimination. KKT order at least 64 with fewer than one eighth nonzero entries selects sparse pivoted LU. Column lists track fill, triangular solves use contiguous factors. |
| `ffi.rs`, `bindings/` | C layout and NumPy callback bridge. Caller owns arrays. The C API updates x in place. |
| `crates/fmincon-cli/src/` | QP stdin driver and in-process timing binary. |

### VERIFIED locally

- [Release gate](../scripts/verify.sh) passed formatting, Clippy with warnings denied, 10 Rust tests, release build, compiled C API smoke test, CLI checks and the hosted-workflow exclusion.
- [Parity harness](../benchmarks/check.py) exercised both algorithms per solver family. The circle and four-variable constrained problem cover all three Hessian choices in both NLP methods. The latter checks feasibility and optimality at 1e-8. The root and bounded fit use the Rosenbrock residual.
- [Kernel measurements](../benchmarks/results.json) include raw samples, versions and residuals. Rust, C, NumPy and SciPy matched integer checksums 4177694176624 (order 17) and 25915876032800 (order 65). The native timers exclude process startup.

### Open limits

Dense model storage bounds problem size even with sparse factorization. No infeasibility certificate or SQP restoration phase. The timing evidence covers dense KKT solves only. MATLAB parity and performance on other hosts remain unverified.

## 2026-12-31 | Empirical solver and benchmark upgrade

### VERIFIED locally

- Compared every field in the [extract](../data/MANIFEST.md) with the staged historical file, including missing values. The 17,093 dates contain 383,792 yields. Of 16,342 nonempty curves, 8,832 have a downward adjacent step. Independent checks used the ordered source columns and the Rust output to recompute the RMS and peak adjustments.
- [Linear least squares](../crates/fmincon-core/src/qp.rs) now uses a thin SVD. The cutoff is machine epsilon times the larger dimension times the largest singular value. Unrestricted solutions are minimum norm. Constrained fits introduce one residual variable per retained singular direction and check stationarity in original coordinates. Empty fits, nonfinite objectives and indefinite Hessians no longer pass as converged.
- [Nonlinear least squares](../crates/fmincon-core/src/least.rs) poisons callback outputs before evaluation and traverses Jacobian rows only on model refresh. Small undamped pivots trigger damping. SQP reuses working-set storage, clears membership and can attempt bounded restoration of nonlinear feasibility when the tangent QP fails. A local check recovered the positive root of x² = 1 from 0.1 in [0, 2].
- Both interior solvers reuse pivoted factors between predictor and corrector. The existing sparse threshold still applies. Checked a sparse 80-variable box QP against direct clipping in addition to the existing sparse LU reuse test.
- [CSV and JSON](../crates/fmincon-cli/src/lib.rs) give identical reports on all dates. The [local gate](../scripts/verify.sh) checks nonnegative fits against SciPy and duplicated columns against NumPy. It checks HC0–HC3, five-lag Bartlett HAC and annual CRV1 against statsmodels. CRV2 uses a separate dense residual-maker calculation for verification, CRV3 uses explicit cluster deletions, and the pairs bootstrap uses independent pseudoinverse refits.
- [Measurements](../benchmarks/results.json) supersede the synthetic timing suite. The daily projection uses pooled blocks. The rolling budget solve uses four-system LDLᵀ blocks with a padded tail. All 16,090 rolling systems include a multiplier. Vector and checksum errors against SciPy or NumPy must each be at most 1e-10. The older nonlinear reference cases retain their solver-specific tolerances. The recorded timings use native compilation, one thread, one warmup and nine measured full-history passes.

### Remaining limits

The benchmarks cover two structured kernels. No MATLAB comparison was run. Rscript was absent. General KKT assembly and the SVD remain dense. SQP restoration requires a strictly better violation and can stall. No infeasibility certificate is available. Covariance estimation only covers unrestricted full-rank linear fits. The original source retrieval timestamp could not be confirmed.
