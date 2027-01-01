# optmodel-rs

A Rust library and command-line tool for algebraic minimization. Build objectives and constraints from indexed expressions, choose a solver, and retrieve primal values and scalar row shadow prices.

## Library

Minimize quadratic allocation cost subject to a shared budget. The solution is `[2, 1]` with cost 6.

```rust
use optmodel_core::{Method, Model, Result};

fn main() -> Result<()> {
    let mut p = Model::new();
    let x = p.var(0., 5., false);
    let y = p.var(0., 5., false);
    p.minimize(x.clone().square() + 2. * y.clone().square());
    p.eq(x + y, 3.);
    let s = p.solve(Method::Interior)?;
    assert!((s.objective - 6.).abs() < 1e-7);
    Ok(())
}
```

Use `p.le(lhs, rhs)` for inequalities and `p.soc(t, tail)` for ‖tail‖₂ ≤ t. The final argument of `var` selects integrality. Negate the objective for maximization. Variable indices follow declaration order. Expressions use positional indices, so keep each model's variables together.

## Command line

```sh
cargo run --release -p optmodel-cli -- interior <<'MODEL'
var 0 5 real
var 0 5 real
min x0 x0 * x1 x1 * 2 * +
eq x0 x1 + 3 -
MODEL
```

Input uses one declaration per line and whitespace-separated postfix expressions. Declare `var lower upper real|int` first. Infinite bounds use `-inf` and `inf`. Expressions support `+ - * / ln exp sin cos sqrt`. Rows `le` and `eq` compare the expression to zero. Separate cone components with `|`, as in `soc x0 | x1 | 4`. For `sqp`, provide a bound-feasible point with `start 1 1`. Output is the objective followed by one value per variable. Errors exit nonzero.

## Algorithms

| Entry point | Method |
|---|---|
| `primal`, `dual` | HiGHS revised simplex with explicit strategy selection and presolve |
| `milp` | HiGHS branch-and-cut with presolve, tableau Gomory, mixed-integer rounding and cover separation, RINS and feasibility pump. The backend schedules cuts and heuristics adaptively. |
| `interior` | Clarabel homogeneous primal-dual embedding for convex LP, QP and SOCP. Sparse CSC data represent ½xᵀPx + qᵀx with Ax + s = b, s ∈ K. |
| `sqp` | Elastic SQP with sparse interior-point subproblems, diagonally regularized Lagrangian Hessians and backtracking on an ℓ₁ merit function |
| `network::min_cost` | Capacitated network simplex with integer flows, lexicographic artificial costs and fundamental-cycle pivots |
| `decomposition` | Benders feasibility and supporting-plane cuts, plus Dantzig–Wolfe pricing against a reusable simplex master |

`Model::derivatives` returns objective and scalar residual values, sparse gradient rows and upper-triangular Hessians. The tape uses analytic chain and product rules in binary64. For a unary operation φ, H(φ(f)) = φ′(f)H(f) + φ″(f)∇f∇fᵀ. Scalar duals use the derivative of the optimal value with respect to the right-hand side. Integer solves omit them.

## Historical industry allocations

The [data manifest](data/MANIFEST.md) documents the value-weighted daily returns from [Kenneth French’s 49 industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), January 3, 2000 through October 30, 2026. Each trading day supplies a separate constrained projection. For observed decimal returns m, minimize ∑ᵢ (½xᵢ² − mᵢxᵢ) subject to ∑ᵢ xᵢ = 1 and 0 ≤ xᵢ ≤ 0.04. The unit budget, unit curvature and 4% cap are modeling choices. Same-day returns serve as inputs. Bound counts use an independent integer basis-point calculation with rational weights so floating-point ties are counted exactly. These allocations describe how often the constraints bind, without estimating future returns or investment performance.

<!-- empirical:start -->
| Historical allocation | Count |
|---|---:|
| Trading days | 6,748 |
| Industry-day observations | 330,652 |
| Zero weights | 10,747 |
| Positive weights below the cap | 307,745 |
| Weights at the cap | 12,160 |
| Days with every weight strictly inside the bounds | 1,207 |

A separate least-squares fit tracks `Banks` with an intercept, `Insur` and `Fin` over the same dates. The columns below show how the uncertainty estimate changes with the error model.

| Term | Coefficient | HC3 SE | Bartlett HAC SE (5 lags) | CRV2 SE (year) |
|---|---:|---:|---:|---:|
| Intercept | -0.00005137 | 0.00009798 | 0.00009823 | 0.00009418 |
| Insur | 0.43774357 | 0.02771736 | 0.03084817 | 0.07904413 |
| Fin | 0.58496062 | 0.01803176 | 0.02237443 | 0.07691923 |

## Same-host allocation benchmark on Apple M5 Max

| Engine (workers) | Median ms | Reference time / Rust time | Weighted checksum | Max Δ checksum | Max Δ weight | Max Δ multiplier | Max budget error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rust (1) | 0.455959 | 1.00× | 3399.860653587019 | 0 | 0 | 0 | 4.44e-16 |
| Clang (1) | 0.625000 | 1.37× | 3399.860653587019 | 0 | 0 | 0 | 4.44e-16 |
| Rust (6) | 0.215584 | 1.00× | 3399.860653587019 | 0 | 0 | 0 | 4.44e-16 |
| Clang (6) | 0.251000 | 1.16× | 3399.860653587019 | 0 | 0 | 0 | 4.44e-16 |
| NumPy | 3.747375 | 17.38× | 3399.860653587019 | 0 | 1.39e-17 | 1.39e-17 | 4.44e-16 |
| SciPy Brent | 74.437833 | 345.28× | 3399.860653587019 | 0 | 3.47e-17 | 3.47e-17 | 1.55e-15 |
<!-- empirical:end -->

[Raw measurements](benchmarks/results.json) record nine measured solves after two warmups of the entire panel per engine. Times include thread creation and joins for parallel solves. They exclude process startup, input parsing, initial bracket construction, output serialization and parity checks. The Rust build uses release optimization, fat LTO, one codegen unit and native CPU tuning. Clang uses `-O3 -mcpu=native` on Apple silicon. Both native engines use the same safeguarded Newton iteration, four accumulation lanes and contiguous row blocks. Rust writes the weights during reduction. C writes them in a final pass. NumPy vectorizes Newton over all dates. SciPy uses Brent’s method separately for each date.

Native speed ratios compare equal worker counts. The Python ratios use the parallel Rust median. Deltas are maximum absolute differences from the first single-worker Rust solve across all timed runs. The checksum uses row-major indices starting at zero and sums xᵢ × (((i mod 127) + 1) / 127). Verification also compares each weight and multiplier, every budget and the clipped stationarity equation to an absolute tolerance of 1e−10. Rscript was absent from PATH on the measured host. These timings apply only to this allocation kernel. There is no SAS or Stata timing.

## File input

```sh
cargo build --release --locked --bins
panel=data/ff49_daily_2000_2026.csv.gz
target/release/optmodel-cli allocate "$panel" 1 0.04 > target/weights.jsonl
target/release/optmodel-cli track "$panel" hc3 Banks Insur Fin
target/release/optmodel-cli track "$panel" crv2:4 Banks Insur Fin
```

Use a CSV with a key in the first column and uniquely named numeric columns, or a JSON array of objects with a `date` key and named numeric fields. Either format can be gzip compressed. CSV retains column order. JSON sorts names. Keys must be unique among retained rows. Empty cells, absent fields, null, NA, N/A, NaN and a single period drop a whole row across all columns. Quote NaN in JSON. Other malformed values and infinities fail. Both commands report the dropped count.

- `allocate FILE BUDGET CAP` writes a JSON header with column order followed by one object per retained row. The library’s `kernel::Batch` supports nonuniform caps and positive inverse curvatures w. It solves xᵢ = clip((mᵢ − λ)wᵢ, 0, cᵢ) with a bracketed Newton step and a bisection fallback.
- `track FILE SE TARGET FACTOR...` fits an unconstrained tracking portfolio by thin SVD. The first coefficient and standard error belong to the intercept. Numerical rank uses σₘₐₓ × max(rows, columns) × binary64 epsilon. With collinear columns, estimates refer to the minimum-norm solution. Individual effects along null directions are unidentified.
- Use `hc0` through `hc3`, `hac:5` for Bartlett weights through lag five in retained row order, or `crv1:4`, `crv2:4`, `crv3:4` to group by the first four bytes of each key. CRV1 uses G(N−1)/((G−1)(N−rank)). CRV2 and CRV3 multiply group residuals by (I−Hgg) raised to −½ and −1 respectively, with no additional scaling. See [cluster covariance conventions](https://jepusto.github.io/clubSandwich/reference/vcovCR.html). Singular leverage adjustments fail. `pairs:999:42` uses 999 independent row resamples and seed 42. A change in bootstrap rank fails the fit. Pairs resampling assumes independent rows. These standard errors apply only to the tracking fit.

## Local verification

Use a current stable Rust toolchain with rustfmt and Clippy, CMake, Clang with libclang, a C++ toolchain, Python 3.10+, NumPy, SciPy with `optimize.milp` and statsmodels. HiGHS builds from bundled C++ source. Set `PYTHON` to choose an interpreter. The script prefers the staged scientific environment when present.

```sh
./scripts/verify.sh
```

The gate checks formatting, release Clippy, release tests, CLI parity, empirical inputs, fit diagnostics and the benchmark. Fresh timings go to `target/results.json`. It also checks that the committed tables match the saved receipt. Use `RECORD=1 ./scripts/verify.sh` to replace the receipt and regenerate both tables. Verification is entirely local.

## Scope and limits

- The CLI has its own grammar. SAS source and data steps require translation. Mixed-integer conic and nonlinear programs are unsupported.
- Interior solves require affine constraints and convex objectives of degree at most two. Sparse LDLᵀ screening can incur fill and is sensitive to conditioning. `Model::violations` reports absolute errors in original units. `Model::solve` rejects a maximum primal violation above 1e−6. Scale large models accordingly.
- SQP finds local stationary points and can stall. Derivative maps and sparse subproblems allocate storage. The allocation loop reuses caller-owned buffers. Extremely ill-scaled inputs can exhaust representable precision.
- Network simplex rebuilds prices each pivot. Column generation needs a feasible initial master and an exact pricing oracle. Benders needs a bounded initial master and valid separating cuts.
- Tracking uses a dense design matrix. Its rank cutoff does not remove dependent constraints in general optimization models. The general solvers have separate correctness checks with solver-specific tolerances. No enterprise solver-suite qualification is implied.

[Codebase ledger](docs/CODEBASE_LEDGER.md) · [MIT license](LICENSE)
