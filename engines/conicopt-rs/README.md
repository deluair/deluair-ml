# conicopt-rs

Solve continuous linear, quadratic and conic programs from Rust. The CLI reads LP, MPS and sparse JSON models. It also builds a long-only minimum-variance portfolio from daily return data.

## Build and run

Use stable Rust, CMake, a C/C++ toolchain and libclang. The workspace links HiGHS and OSQP. Run the included dataset from the repository root.

```sh
cargo build --locked --release --bin conicopt
target/release/conicopt minvar data/ff49_daily_2000_2026.csv.gz
```

For other models, select a solver and supply a file.

```sh
target/release/conicopt simplex model.mps
target/release/conicopt crossover model.lp
target/release/conicopt ipm model.json
target/release/conicopt admm model.mps
```

LP and MPS solutions use the original objective sense, offset and column order. Simplex and crossover print shadow prices. IPM and ADMM report primal feasibility, stationarity, complementarity and dual-sign residuals for the minimization model. Nonoptimal results exit with an error.

- **CSV or CSV.gz** starts with `date` followed by distinct series names. Use increasing, lexicographically sortable date keys and decimal returns. The reader drops a whole date for blank, NA, NaN, N/A or null cells, reports the skipped count and rejects malformed or infinite values. Convert numeric missing codes before import.
- **JSON** accepts `p`, `q`, `a`, `lower` and `upper` for the minimization problem below. Matrices use zero-based CSC fields `m`, `n`, `colptr`, `rowval`, `nzval` with strictly increasing rows per column. Store only the upper triangle of `p`. A null endpoint opens that side of the interval. For an LP, use an empty Hessian with the correct dimensions and zero column pointers.

## Rust API

Add `conicopt-core` as a path dependency on `crates/conicopt-core`. For the problem

$$\min_x \tfrac12 x^T P x + q^T x \quad \text{subject to}\quad l\le Ax\le u,$$

supply canonical compressed sparse columns, only the upper triangle of the positive semidefinite Hessian, and infinite bounds for open sides.

```rust
use conicopt_core::{Admm, Csc, Outcome, Qp, SolverStatus};

fn main() -> Result<(), String> {
    let model = Qp {
        p: Csc::identity(2),
        q: vec![-2., -1.],
        a: Csc::from(&[[1., 1.], [1., 0.], [0., 1.]]),
        lower: vec![1., 0., 0.],
        upper: vec![1., 1., 1.],
    };
    let s = model.ipm()?;
    assert_eq!(s.status, SolverStatus::Solved);
    let mut admm = Admm::new(model)?;
    admm.warm_start(&s.x, &[0.; 3])?;
    admm.update_cost(&[-1., -2.])?;
    match admm.solve() {
        Outcome::Optimal { x, .. } => assert!((x[1] - 1.).abs() < 1e-6),
        other => return Err(format!("{other:?}")),
    }
    Ok(())
}
```

## Methods

- **Interior point.** `conic(p, q, a, b, cones)` solves with $Ax+s=b$ and $s\in K$. Order the zero, nonnegative, second-order and exponential blocks to match the rows. Clarabel 0.11.1 provides the homogeneous embedding, Mehrotra predictor-corrector, Ruiz equilibration and sparse QDLDL factorization. `Qp::ipm` places equalities first, then finite lower and upper faces in row order. For LPs and QPs the absolute gap, relative gap and feasibility targets are 1e-11. `row_duals` converts expanded multipliers to signed interval prices. `residuals` computes infinity norms in model units.
- **LP.** `LinearModel::read`, `write` and `from_qp` handle file and matrix input. `simplex(None)` selects HiGHS dual revised simplex with presolve, steepest-edge pricing and Forrest-Tomlin updates. `crossover()` runs HiGHS IPM with crossover enabled. Pass the returned basis to `simplex(Some(&basis))` on a compatible model, or call `update_row` and reoptimize in place. `ranges()` returns objective coefficient and row bound endpoints for the current optimal basis. Shadow prices are local derivatives and can change at a breakpoint.
- **ADMM.** OSQP 0.6.3 reuses its workspace across cost and bound updates. Changing constraint types may require refactorization. The adapter enables polishing and sets all four solve and infeasibility tolerances to 1e-8. For a primal infeasibility ray $y$, the Rust verifier requires $A^Ty=0$ and $u^Ty_+ + l^Ty_- < 0$, where $y_-=\min(y,0)$. It rejects nonzero weights on infinite endpoints. For dual infeasibility it checks $Pd=0$, $q^Td<0$ and $Ad\in\operatorname{rec}([l,u])$. Sparse rational elimination reconstructs candidates from the numerical support and checks every condition exactly over the binary input values.

## Empirical results

[Daily value-weighted industry returns](data/MANIFEST.md) from Kenneth French’s [Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) cover 2000-01-03 through 2026-10-30. The October 2026 vintage contains 6,748 complete dates and 49 industries. Each allocation uses one set of nonnegative weights summing to one over the entire sample. These in-sample comparisons use future observations relative to the historical dates.

| Allocation | Daily sample standard deviation | Worst daily return |
|---|---:|---:|
| Equal weights | 1.222405% | -11.510816% |
| Minimum variance QP | 0.899811% | -9.108789% |
| Minimum worst-day loss LP | 1.060039% | -6.915426% |

**QP.** The centered return matrix has rank 49. The largest weight is Food at 29.757829%. Of the 49 weights, 13 exceed 1e-10. The largest absolute weight difference from SciPy SLSQP followed by an active-set KKT solve was 8.271e-15. The model retains singular values above the largest singular value times machine epsilon times the larger matrix dimension. Scaling the Hessian by its largest eigenvalue preserves the minimizer. Reported variance uses the original returns and a sample denominator.

**LP.** One variable bounds all daily portfolio losses from above. The LP minimizes this bound. The binding dates were 2008-10-09, 2008-12-01, 2020-03-12, 2020-03-16. Simplex and crossover matched the SciPy HiGHS objective exactly. Clarabel’s absolute objective difference was 3.580e-15. SciPy and the native LP adapter both use HiGHS.

## Same-host ADMM benchmark

The stress workload projects each day’s industry returns onto a zero-sum vector with entries bounded by ±0.02. It minimizes the sum of squared deviations over 330,652 variables with one equality per date. The daily mean couples the industries, and 22,817 entries finish at a bound.

[Recorded measurements](benchmarks/results.json) on Apple M5 Max, 2026-12-31 UTC. Each median uses 9 timed runs of 224 scaled ADMM sweeps with rho = 1. The ratio divides each median by Rust’s median. Errors cover both the projected and scaled dual vectors.

| Implementation | Median ms | Time / Rust | Max absolute difference vs Rust | Max absolute error vs bisection |
|---|---:|---:|---:|---:|
| Rust | 4.095916 | 1.000× | 0 | 2.331e-15 |
| Clang C | 4.470000 | 1.091× | 0 | 2.331e-15 |
| NumPy | 96.170834 | 23.480× | 0 | 2.331e-15 |
| SciPy CSR | 97.322084 | 23.761× | 0 | 2.331e-15 |

All four outputs had the same SHA-256 digest over little-endian binary64 values in date order, projected values first and then duals. The largest absolute daily sum was 1.120e-14. An independent bisection solve finds each scalar shift that makes the clipped returns sum to zero.

Both native implementations use 6 threads, 16-date tiles and a fused sweep. Rust uses `-C target-cpu=native` and Clang uses `-O3 -mcpu=native -ffp-contract=off`. NumPy uses in-place operations. SciPy replaces the dense sum with a CSR aggregation. Python BLAS threads are capped at one. The ratios reflect these execution choices.

Native samples run in three batches of three, reversing order in the middle batch. Each native process and Python implementation warms up twice. Timers include native worker creation and joining, and exclude file access, startup, layout conversion, state reset, output conversion and checksums. Neither Rscript nor Stata was on PATH.

## Local verification and limits

Run `./scripts/verify.sh` for formatting, Clippy, release tests, solver comparisons, data integrity, benchmark parity and repository hygiene. Use Python 3.11 or later with NumPy and SciPy. The script prefers `/tmp/sota-venv/bin/python` and falls back to `python3`. Use `./scripts/verify.sh --record` to replace the checked-in results after all checks pass. Timings vary with host load.

- The timed kernel is `NeutralProjection::iterate`. General sparse solves, presolve, factorization, CSV ingestion, SVD and rational recovery have different costs. The benchmark establishes no end-to-end advantage over a general solver.
- Supply convex models. Diagonal and two-by-two principal minor checks can reject some indefinite Hessians but cannot prove positive semidefiniteness. Singular panels can have nonunique weights. A constant panel has no estimable variation. The portfolio path forms a dense covariance model.
- Integer variables are unsupported. Cone products require the library API. File I/O follows HiGHS format and scaling limits. Rescale models before finite inputs reach backend infinity thresholds.
- Exact certification applies to ADMM infeasibility rays. Recovery can fail or incur substantial fill-in. `UnverifiedRay` is inconclusive. Optimal solutions and interior-point statuses use floating-point tolerances.

[MIT license](LICENSE). Dependencies retain their own licenses.
