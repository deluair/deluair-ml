# Codebase Ledger — `pdslasso-rs`

Last verified: `2026-12-31` (`v0.2.0-sota-v2`).

## Architecture Overview

Pure `std` Rust workspace (`#![forbid(unsafe_code)]`, zero runtime external dependencies in `pdslasso-core` and `pdslasso-cli`), targeting full algorithmic parity with Stata's `lassopack` (`lasso2`, `rlasso`, `pdslasso`, `ivlasso`), built-in `dsregress`/`poregress`/`xporegress`/`dslogit`/`dspoisson`/`poivregress`/`xpoivregress`, and `ddml`.

### Workspace Layout

| Path | Role | Key Public APIs / Artifacts |
|---|---|---|
| `crates/pdslasso-core/src/lib.rs` | Public crate surface | Re-exports all estimators, configs, VCEs, CSV, basis, JSON |
| `crates/pdslasso-core/src/linalg.rs` | Linear algebra, QR/OLS, VCEs, HDFE, NNLS, special functions | `dot` / `axpy` (8-wide unrolled), `symmetric_eigen` (Jacobi), `ols_fit` (diagonally preconditioned Cholesky + iterative refinement with column-pivoted MGS QR fallback), `ols_vcov` (`Homoskedastic`, `Hc0`–`Hc3`, `Cluster`/CRV1, `Crv2` Bell–McCaffrey $O(G k^3)$, `Crv3` MNW $O(G k^3)$, `Hac` Newey–West Bartlett, `WildBootstrap`), `absorb_hdfe`, `partial_out_controls`, `ridge_closed_form`, `solve_nnls`, `CscMatrix` |
| `crates/pdslasso-core/src/lasso.rs` | `lasso2` suite & SoA engine | `PreparedX` (parallel contiguous column-major SoA), `PreparedDesign` (lazy Gram row cache), `fit_lasso`, `fit_lasso_path`, `cv_lasso`, `select_by_ic`, `compute_lambda_max` |
| `crates/pdslasso-core/src/rlasso.rs` | BCH (2012, 2014) rigorous plugin Lasso | `fit_rlasso`, `fit_rlasso_with_prepared_x` (shares `PreparedX` across equations), homoskedastic/heteroskedastic/cluster loadings, X-independent & CCK multiplier bootstrap |
| `crates/pdslasso-core/src/pds.rs` | Double-selection, partialling-out, nonlinear GLMs | `fit_pds_ols` (`dsregress`, `poregress`, `xporegress`), `fit_ds_glm` (`dslogit`, `dspois` post-selection + cross-fit Neyman-orthogonal scores) |
| `crates/pdslasso-core/src/ivlasso.rs` | High-dimensional IV & weak-IV diagnostics | `fit_iv_lasso` (`ivlasso`, `poivregress`, `xpoivregress`), just- & over-identified 2SLS, first-stage effective `F`, CHS (2015) sup-score + bootstrap, Anderson–Rubin test & exact quadratic 95% CI |
| `crates/pdslasso-core/src/ddml.rs` | Multi-learner cross-fitted DML stacking | `fit_ddml` (PLR, Interactive ATE/ATET, PLIV, Interactive IV/LATE), fast Gram-cached Ridge CV, 32-bin histogram CART Random Forest & GBT, NNLS/simplex stacking, median-across-splits aggregation |
| `crates/pdslasso-core/src/csv.rs` | Real-world CSV ingestion | `CsvTable::parse`, `is_missing_token` (blank, `.`, `NA`, `NaN`, `null`), `f64_column_opt`, `extract_complete_cases` |
| `crates/pdslasso-core/src/basis.rs` | High-dimensional dictionary builder | `expand_basis` (standardized polynomials, empirical quantile hinge splines, pairwise & quadratic/cubic interactions) |
| `crates/pdslasso-core/src/json.rs` | Zero-dep JSON parser/serializer | `JsonValue`, matrix/slice converters |
| `crates/pdslasso-cli/src/main.rs` | CLI binary `pdslasso` | All 12 subcommands, CSV missing-value deletion, `--poly`, `--vce crv2|crv3|hac|wild`, `--hac-lags` |
| `crates/pdslasso-cli/src/bin/bench_kernel.rs` | In-process kernel benchmark driver | Pure in-process 9-run median timing + bit-identical `.bin`/`.csv` matrix export for C, R, Python, Stata |
| `data/` | Real empirical microdata (`0.71 MiB`) | `sipp1991_401k.csv`, `nlsw88.csv`, `mroz.csv`, `MANIFEST.md` |
| `benchmarks/` | 5-engine benchmark & parity harness | `bench_c.c`, `bench_r.R`, `bench_stata.do`, `run_benchmarks.py`, `results.json` |
| `scripts/verify.sh` | 100% local CI parity gate | Zero-workflow, zero-leakage, purity, SHA-256 manifest, `fmt`, `clippy`, `cargo test --release`, `ruff`, live parity, `README.md` sync |

## Key Engineering Decisions & Invariants

1. **Zero-dependency & Panic-Free Core:** `crates/pdslasso-core/Cargo.toml` has an empty `[dependencies]` table; both `pdslasso-core/src` and `pdslasso-cli/src` forbid `unsafe`, `.unwrap(`, `.expect(`, `panic!`, `todo!`, and `unimplemented!`. Enforced by `scripts/verify.sh`.
2. **Lazy-Gram Active-Set Coordinate Descent (`lasso.rs`):** For `p <= 4096`, `PreparedDesign` lazily computes Gram rows `G[j, :] = (X^T x_j) / W` only when variable `j` enters the active set, reducing active-set coordinate passes from $O(n \cdot s)$ to $O(s^2)$ inside L1 cache and eliminating residual vector sweeps during CD. Reusing `PreparedX` across `Y ~ X` and `D ~ X` in `pds.rs`/`ivlasso.rs` avoids redundant `O(n p)` standardization.
3. **Fast Well-Conditioned Cholesky + Pivoted QR Fallback (`linalg.rs`):** For `n >= 2048, k <= 160, !compute_leverage`, `ols_fit` runs diagonally preconditioned Cholesky (`D^{-1/2} G D^{-1/2}`) with 1 step of iterative refinement (matching QR to ~`1e-15`), automatically falling back to Businger–Golub column-pivoted MGS QR whenever the scaled Cholesky diagonal drops below `1e-5` or columns are collinear.
4. **Compact $O(G k^3)$ CRV2 & CRV3 (`linalg.rs`):** Exploits the identity $X_g^T f(H_{gg}) e_g = (X^T X)^{1/2} f((X^T X)^{-1/2} X_g^T X_g (X^T X)^{-1/2}) (X^T X)^{-1/2} (X_g^T e_g)$ via Jacobi eigendecomposition, avoiding any $n_g \times n_g$ allocation while matching `clubSandwich::vcovCR(..., "CR2")` and MNW `CR3` to `<= 6.8e-11`.
5. **100% Local Verification:** No `.github/workflows/*.yml` files exist; all verification runs locally via `./scripts/verify.sh`.
