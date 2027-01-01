# Codebase ledger

## VERIFIED 2026-12-31 UTC, empirical solver upgrade

- **Data.** [Manifest](../data/MANIFEST.md) records the Kenneth French October 2026 source ZIP, staged CSV and committed gzip. Matched 6,748 dates and all 330,652 decimal returns to the value-weighted table with exact decimal conversion. The local gate checks both dataset hashes, chronology and dimensions.
- **Panel and JSON.** `panel.rs` reads CSV or gzip, drops incomplete dates and uses thin SVD on centered returns to construct the long-only simplex QP. The full panel has rank 49. Manual slices of 2, 20 and 50 observations gave ranks 1, 19 and 49, matching NumPy. Masking one cell in the first 100 observations excluded exactly one date. `Qp::read_json` accepts canonical CSC and null open endpoints.
- **Sparse solver boundaries.** `lib.rs` checks Hessian diagonals and pairwise principal minors, rejects RHS magnitudes near Clarabel infinity, expands interval faces directly in column order, maps multipliers back to signed prices and computes KKT residuals. The LP/QP stopping targets are 1e-11. `lp.rs` transposes upper CSC directly and rejects extreme finite costs or bounds before model creation and extreme finite bounds before row updates. File parsing still uses native HiGHS limits.
- **ADMM.** OSQP polishing is enabled. Solve and infeasibility tolerances are 1e-8. Cost and bound changes update the model used for exact certification. `certificate.rs` borrows equation maps and eliminates only supported coordinates. A numerical ray that fails exact recovery remains unverified.
- **Empirical checks.** [Results](../benchmarks/results.json) record a full-sample worst-day LP, a minimum-variance QP and a coupled ADMM projection. SciPy HiGHS and the native HiGHS adapter share a solver family. The independent IPM objective agreed to 1e-10 for both models. The covariance reference refines SciPy SLSQP’s support with the equality KKT solve and checks inactive gradients.
- **Timing.** The earlier diagonal benchmark is superseded. Rust and Clang use 16-date tiles, six workers and 224 sweeps. All four engines produced matching binary64 digests over both vectors in nine timed runs per engine. Bisection checks both vectors independently. These timings exclude general sparse factorization, ingestion and SVD. Rscript and Stata were unavailable on PATH.
- **Local gate.** `./scripts/verify.sh` passed rustfmt, Clippy, eight release integration tests, release builds, analytical file solves, empirical comparisons, digest checks and repository hygiene. `--record` replaces the checked-in measurements. No hosted workflow is required.

## Historical baseline, 2026-12-30 EST

| Module | Contract |
|---|---|
| `conicopt-core/src/lib.rs` | Validate canonical CSC and upper P. Expand interval constraints to equality and signed nonnegative rows. Clarabel handles ordered cone products. |
| `lp.rs` | Own the HiGHS handle. Transpose the Hessian at the ABI boundary. Normalize file maximization for QP export, keep the objective offset separate and append bounded columns as unit rows. Native basis and price indices retain model order. |
| `admm.rs` | Reuse OSQP state. Translate unbounded sides to OSQP sentinels. The separate diagonal kernel tiles independent coordinates, processes paired NEON steps and handles scalar tails. |
| `certificate.rs` | Solve homogeneous equalities over binary64-derived rationals and check strict separation or recession. Never promote an unchecked candidate. |
| `conicopt-cli/src/main.rs` | File solve dispatch and original-sense objective reporting. |
| `conicopt-cli/src/bin/kernel.rs` | In-process kernel timing. C and Python counterparts live under `benchmarks/`. |

Release receipt from `scripts/verify.sh` on Apple M5 Max, 2026-12-31 UTC. Formatting and Clippy passed. Eight integration tests passed, covering malformed input, SOC and exponential optima, mixed rows and warm starts, exact rays, feasibility boundaries, crossover and ranging, LP/MPS Hessian round trips, and vector tails. SciPy checked four LP modes and two QP modes to absolute tolerance 1e-6. All four kernels agreed bit-checksum for every sample in the historical results file.

Resolved during verification. IEEE infinities interfered with OSQP ray detection. The adapter now uses the native finite sentinel while the verifier retains original bounds. Explicit column and row names eliminate HiGHS export warnings for matrix-built models.

Coverage limits. The release gate exercises one host and analytical problems. It does not certify arbitrary input conditioning, worst-case rational fill-in or full-solver throughput.
