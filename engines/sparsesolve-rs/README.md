# sparsesolve-rs

Pure Rust direct solvers for square sparse real systems. The core uses the standard library only. CSC and CSR inputs require sorted, unique indices. Triplets may be unordered and duplicates are summed. Both triangles of a symmetric matrix must be present and agree exactly.

## Choosing a solver

| CLI | System | Factorization |
| --- | --- | --- |
| `chol` | Positive definite | Left-looking supernodal Cholesky, $PAP^T=LL^T$ |
| `mixed` | Positive definite | Single-precision Cholesky solves with double-precision residuals and corrections to the solution |
| `bk`, `rook` | Symmetric indefinite | Bunch-Kaufman or rook pivoting, $P(A+E)P^T=LDL^T$, with scalar and 2×2 blocks |
| `gp`, `mf` | General | Gilbert-Peierls or multifrontal LU, $PAQ=LU$, with column partial pivoting |

Use `amd` for approximate minimum degree on the symmetric graph, `colamd` for column ordering on the row hypergraph, `nd` for nested dissection by BFS level separators, or `natural` to keep the input order. Defaults are COLAMD for LU and AMD otherwise.

## CLI

Provide `n nnz`, then zero-based `row column value` triples and one length-`n` right-hand side. Whitespace separates fields. This example returns 1 and 2 on separate lines.

```sh
printf '2 4\n0 0 4\n1 0 1\n0 1 1\n1 1 3\n6 7\n' | cargo run --release --bin sparsesolve -- chol amd
```

### CSV and JSON

After `cargo build --release`, the following commands read files directly.

```sh
printf 'row,column,value\n0,0,4\n1,0,1\n0,1,1\n1,1,3\n0,rhs,6\n1,rhs,7\n' > /tmp/solve.csv
target/release/sparsesolve gp colamd /tmp/solve.csv
target/release/sparsesolve smooth data/ff49.csv 4 0.02 > /tmp/smoothed.csv
printf '[["y","a","b"],[1,0,0],[3,1,1],[5,2,2],[null,3,3]]' > /tmp/fit.json
target/release/sparsesolve ols /tmp/fit.json hc1
```

Use a header row in CSV or a JSON array of rows with the header first.
For a linear system, supply the ordering before the filename. The header must be
`row,column,value`. Give each zero-based row exactly one `rhs` record.
Missing coefficients and RHS values are errors. Singular systems return a
factorization error when a zero pivot is encountered.

`smooth FILE LAMBDA SCALE` reads a label column and one or more series in
observation order. Both parameters must be positive. Empty cells, NA, NaN,
null and JSON null mark missing observations. They receive zero observation
weight and full smoothing weight on adjacent edges. A completely missing
series is rejected. The output preserves labels and column names.

`ols FILE [METHOD]` fits a dense least-squares model with an intercept.
The first numeric column is the response, followed by regressors. For
cluster methods prepend a cluster ID. Rows containing missing fields are
dropped. The JSON result includes the number dropped, numerical rank,
minimum-norm coefficients, residual sum of squares and optional standard
errors. The example above has rank two and splits the slope equally across
the duplicated predictors. Singular values at or below
`max(n,p) * f64::EPSILON * largest_singular_value` are discarded.
Inference for a rank-deficient design describes that particular minimum-norm
solution. Individual aliased effects are unidentified.

| Method | Convention |
| --- | --- |
| `none` (default) | Coefficients only, including underdetermined designs |
| `hc0` to `hc3` | Sandwich diagonal with raw, degrees-of-freedom, or leverage adjustments |
| `crv1` | One-way clusters, multiplier G/(G−1) × (n−1)/(n−rank) |
| `crv2`, `crv3` | Adjust each cluster residual by the inverse square root or inverse of its residual-maker block. CRV3 uses (G−1)/G |
| `hac:5` | Bartlett weights through lag 5 in complete-row order, no degrees-of-freedom multiplier |
| `wild:999` | Sample SD across 999 fixed-design Rademacher residual bootstrap draws with a fixed seed |

Change the lag or draw count after the colon. Leverage corrections reject
singular adjustments. These options belong to the CLI's small dense regression
adapter. The sparse core remains dependency-free.

## Library

Add `sparsesolve-core` from this Git repository or use the local path `crates/sparsesolve-core`.

```rust
use sparsesolve_core::{Csc, Error, Ordering};

fn main() -> Result<(), Error> {
    let a = Csc::new(2, vec![0, 2, 4], vec![0, 1, 0, 1], vec![4., 1., 1., 3.])?;
    let plan = a.analyze(Ordering::Amd).symbolic(&a)?;
    let mut b = [6., 7.];
    plan.factor(&a)?.solve_with_workspace(&mut b, &mut [0.; 2])?;
    assert!((b[0] - 1.).abs() < 1e-12 && (b[1] - 2.).abs() < 1e-12);

    let updated = a.with_values(vec![5., 1., 1., 4.])?;
    let result = plan.mixed(&updated)?.solve(&[7., 9.], 1e-13, 10)?;
    assert!(result.converged);
    Ok(())
}
```

Cholesky reuses the elimination tree, supernodes, scatter map and contributing panels. Mixed refinement solves $A d=b-Ax$ with the low-precision factor and stops when $\|b-Ax\|_\infty \le \text{tol}(\|A\|_\infty\|x\|_\infty+\|b\|_\infty)$ or the correction budget expires. Check `converged`.

For general matrices, call `analysis.lu(&a, LuMethod::GilbertPeierls)` and then `lu.refactor(&updated)`. Replay checks the active column maximum at every pivot and rebuilds on incompatible fill or pivot changes. For KKT matrices, `analysis.ldl(&a, Pivot::Rook, reg)` accepts a static diagonal shift, dynamic pivot floor and optional signs in original variable order. Both perturbations default to zero. Use `diagonal_shifts()` to recover the diagonal of $E$. Inertia refers to the perturbed system.

`Lu::solve_transpose_in_place` solves the adjoint system and `rcond_one`
estimates reciprocal 1-norm conditioning. `Csc::residual` returns the largest
absolute residual and both normwise and componentwise backward errors.
A small residual alone does not establish a small forward error.

For many RHS, use `Lu::solve_many` on contiguous columns or
`Lu::solve_interleaved` on row-major arrays of fixed width.
`BlockLu::factor` checks that no entries cross the requested block boundaries
before distributing solves across scoped threads. For an SPD matrix with
nonzeros only on the diagonal and at offsets ±s, use `ChainLdl::from_csc`.
`ChainLdl::factor_solve` accepts the two bands directly and uses caller scratch.

## Daily industry returns

The [committed panel](data/ff49.csv) contains 330,652 observed value-weighted
returns across 49 industries and 6,748 trading days from 2000-01-03 through
2026-10-30. [Source and exact checksums](data/MANIFEST.md) identify the
October 2026 vintage. Each series is smoothed by minimizing

$$
\sum_t (x_t-r_t)^2 + \sum_{t>1} w_t(x_t-x_{t-1})^2,
\qquad w_t=\frac{4}{1+((r_t-r_{t-1})/0.02)^2}.
$$

A large change lowers the smoothing penalty across that edge. For example,
Oil's −19.89% return on 2020-03-09 remains a −18.301% move after smoothing.
The fit uses neighboring observations on both sides of a date and is descriptive.

<!-- findings -->
| Industry | Mean daily | Sample SD | Worst date | Return | Smoothed that day |
| --- | ---: | ---: | --- | ---: | ---: |
| Banks | 0.0440% | 1.834% | 2009-01-20 | -16.96% | -15.512% |
| Chips | 0.0582% | 1.962% | 2020-03-16 | -14.03% | -12.812% |
| Oil | 0.0530% | 1.784% | 2020-03-09 | -19.89% | -18.301% |
| Util | 0.0439% | 1.185% | 2020-03-16 | -11.67% | -10.327% |
<!-- /findings -->

## Same-host measurements

[Raw timings, versions, checksums and absolute errors](benchmarks/results.json)
come from nine in-process runs of eight calls after two warmup batches.
Times include RHS copying or output allocation. File parsing, assembly,
process startup and result export are outside the timers. Each ratio is the
row's time divided by the Rust median for the indicated worker count.
All rows use one worker unless marked ×4. The four-worker comparison
includes thread creation and joins in Rust and C. SciPy and R run with
BLAS thread limits of one. Rust uses release mode with fat LTO, one codegen
unit and `-C target-cpu=native`. Apple Clang uses `-O3 -mcpu=native`.

<!-- timings -->
Measured on Apple M4 (macOS-27.3.1-arm64-arm-64bit) on 2026-12-31 UTC.

| Workload | Engine | Median ms | vs Rust 1 | vs Rust 4 | Max Δx | Max residual | Δsum |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chains | Rust | 0.31321 | — | — | 0 | 8.33e-17 | 0 |
| Chains | Clang | 0.35013 | 1.12× | — | 0 | 8.33e-17 | 0 |
| Chains | SciPy SuperLU | 1.73608 | 5.54× | — | 2.78e-17 | 8.33e-17 | 2.84e-14 |
| Chains | SciPy LAPACK | 0.81407 | 2.60× | — | 5.55e-17 | 9.02e-17 | 0 |
| Chains | R Matrix | 1.11574 | 3.56× | — | 5.55e-17 | 9.02e-17 | 0 |
| Factor + solve | Rust | 0.67694 | — | — | 0 | 8.33e-17 | 0 |
| Factor + solve | Clang | 0.67400 | 1.00× | — | 0 | 8.33e-17 | 0 |
| Factor + solve | SciPy SuperLU | 32.41013 | 47.88× | — | 4.16e-17 | 8.33e-17 | 2.84e-14 |
| Factor + solve | SciPy LAPACK | 2.01962 | 2.98× | — | 5.55e-17 | 9.02e-17 | 0 |
| Factor + solve | R Matrix | 4.05601 | 5.99× | — | 5.55e-17 | 9.02e-17 | 0 |
| Network | Rust | 0.48746 | — | 2.71× | 0 | 4.58e-16 | 0 |
| Network | Rust ×4 | 0.18018 | 0.37× | — | 0 | 4.58e-16 | 0 |
| Network | Clang | 0.78363 | 1.61× | 4.35× | 4.44e-16 | 6.52e-16 | 5.68e-14 |
| Network | Clang ×4 | 0.25938 | 0.53× | 1.44× | 4.44e-16 | 6.52e-16 | 5.68e-14 |
| Network | SciPy SuperLU | 2.28123 | 4.68× | 12.66× | 4.44e-16 | 3.61e-16 | 5.68e-14 |
| Network | R Matrix | 3.26562 | 6.70× | 18.12× | 2.22e-16 | 5.69e-16 | 0 |
<!-- /timings -->

Δx is the largest absolute solution difference against single-worker Rust.
Δsum compares unrounded sums using Python's `math.fsum`. Residuals are
maxima of |Ax−b| across all entries. The verifier requires all three measures
to be at most 1e−10 and checks for nonfinite outputs.

- **Chains** solves the smoothing equations with 330,652 unknowns and
  991,858 nonzeros. Rust and Clang use interleaved LDLᵀ factors with
  reciprocal pivots. R Matrix uses simplicial CHOLMOD LDLᵀ. SciPy uses
  SuperLU and, separately, LAPACK `dpttrs` on series-major tridiagonal
  storage with zero edges between series. All reuse their factors.
- **Factor + solve** repeats the same problem including numerical
  factorization. Rust and C fuse elimination and forward substitution.
  R calls `update` on the CHOLMOD factor, LAPACK calls `dpttrf`, and SciPy
  rebuilds `splu` with natural ordering. That last path includes symbolic
  work, which explains part of the speed gap.
- **Network** uses the preceding 252 sessions to estimate a correlation
  matrix every 32 sessions. For each industry column, retain its five
  strongest other correlations by absolute value, keep their signs and
  rescale to absolute column sum 0.65. Solve $(I-W)X=R$ for the next
  32 observed return vectors. The 203 complete windows give 9,947 rows,
  59,682 nonzeros and 32 RHS. This is an illustrative propagation model.
  Rust uses Gilbert–Peierls LU, R uses Matrix sparse LU, and C traverses
  the strict CSC triangles exported from SciPy SuperLU after verifying
  identity permutations. All use natural ordering and reuse factors.
  Four-worker runs split at 49-row block boundaries.

The four-worker network solve exceeds 10× against single-worker SciPy and R
on this host. Single-worker solves fall short of that target. Rust and C
are close on chain factorization plus solve, where Clang was 0.44% faster. These timings do not establish
performance on arbitrary sparse graphs or against commercial solvers.

## Local verification and limits

Run `./scripts/verify.sh` with Rust, rustfmt, Clippy, Clang, Python with
NumPy and SciPy, and R with Matrix when available. Set `PYTHON` to override
interpreter discovery. Verification checks for tracked runner files and
hosted workflows, runs release tests, checks all six sparse methods under
four orderings against SciPy, checks inference against NumPy and regenerates
the JSON. Run `python3 scripts/render_results.py` to refresh the tables.

Factorization can allocate as fill grows. Multifrontal LU uses single-pivot
dense fronts and LDLᵀ rebuilds its Schur maps. The ordering heuristics can
differ from SuiteSparse. There is no general parallel factorization or
out-of-core storage. Mixed Cholesky equilibrates the diagonal and scales
each RHS before narrowing, but f32 can still lose definiteness or stagnate.
The stopping test is normwise. Check componentwise errors on badly scaled
systems. Dense SVD and the input adapters require data to fit in memory.
