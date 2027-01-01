# nlpopt-rs

Smooth nonlinear minimization in Rust with analytic derivatives. The core has no external dependencies. All methods share one problem interface and return a status, iterate, objective, iteration count and first-order residual.

## Choosing a method

| Method | Constraints | Step and globalization |
| --- | --- | --- |
| `InteriorPoint` | Equalities, inequalities, bounds | Primal-dual logarithmic barrier with a Wächter–Biegler-style filter, fraction-to-boundary steps, second-order correction and proximal Gauss–Newton restoration |
| `Lbfgsb` | Bounds | Generalized Cauchy point along the projected gradient path, compact limited-memory BFGS, free-variable Newton solve and weak Wolfe search |
| `Slsqp` | Equalities, inequalities, bounds | Kraft-style dense least-squares subproblems, active-set QR, elastic relaxation, damped BFGS and weighted L1 merit search |
| `TrustRegion` | Unconstrained | Steihaug–Toint Newton-CG, truncated at negative curvature or the trust boundary |

For inequalities $c_i(x) \ge 0$, the barrier minimizes $f(x)-\mu\sum_i\log s_i$ subject to $c_i(x)=s_i>0$ at feasibility. The filter compares barrier value and L1 constraint error. Sparse LDLᵀ factorization checks the KKT inertia and retries with diagonal shifts when necessary.

Newton-CG models $g^T p + p^T H p/2$ on $\|p\|_2 \le \Delta$. The actual-to-predicted decrease ratio controls acceptance and radius updates. The lower-level `CgWorkspace::step` accepts a matrix-vector product and reuses its buffers.

## Library

Add `nlpopt-core = { git = "https://github.com/deluair/nlpopt-rs" }` under Cargo's `[dependencies]`. This example minimizes squared distance to 2 over the interval [0, 1].

```rust
use nlpopt_core::{minimize, Method, Options, Problem, Status};

struct Distance;
impl Problem for Distance {
    fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
        g[0] = 2.0 * (x[0] - 2.0);
        (x[0] - 2.0).powi(2)
    }
}

let result = minimize(&Distance, Method::Lbfgsb, vec![0.0],
                      &[0.0], &[1.0], Options::default());
assert_eq!(result.status, Status::Converged);
assert_eq!(result.x, [1.0]);
```

Use signed infinities for absent bounds. Return equality and inequality counts from `dimensions`. In `constraints`, write equality residuals first, then inequalities, and append zero-based Jacobian triplets. Both second-order solvers require `hessian` to return true and append the lower triangle of $\nabla^2(f+\lambda^T c)$. Inequality multipliers use the nonpositive sign convention. Buffers start empty and duplicate entries add.

## Empirical fits

The [daily return file](data/ff49.csv) contains 6,748 trading days for 49 US industry portfolios, from 2000-01-03 through 2026-10-30. Each column holds value-weighted returns in decimal units. The [manifest](data/MANIFEST.md) records the comparison against the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), October 2026 vintage.

How closely can four other industry returns track the `Banks` portfolio on the same days? The unrestricted fit includes an intercept. L-BFGS-B restricts all slopes to be nonnegative. SLSQP and the interior-point solver also require the slopes to sum to one. The table reports daily in-sample root mean square error in basis points (bp). Slopes are dimensionless.

<!-- fits -->
| Solver | Intercept (bp) | Insur | Fin | RlEst | Util | RMSE (bp) | Max coefficient error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TrustRegion | -0.3887 | 0.386187 | 0.499462 | 0.190525 | -0.057743 | 78.4189 | 3.331e-16 |
| Slsqp | fixed at 0 | 0.320555 | 0.503659 | 0.175786 | 0.000000 | 78.8696 | 3.561e-12 |
| InteriorPoint | fixed at 0 | 0.320555 | 0.503659 | 0.175786 | 0.000000 | 78.8696 | 4.404e-11 |
| Lbfgsb | fixed at 0 | 0.363543 | 0.498262 | 0.184077 | 0.000000 | 78.5985 | 3.958e-11 |
<!-- /fits -->

Both budget-constrained fits put about half the weight on `Fin` and effectively none on `Util`. The unrestricted fit assigns a negative slope to `Util`. Reference coefficients come from statsmodels OLS, SciPy nonnegative least squares and an enumeration of all nonempty faces of the four-weight simplex.

```sh
cargo build --release --locked
target/release/nlpopt fit trust data/ff49.csv Banks Insur,Fin,RlEst,Util hac:5
target/release/nlpopt fit trust data/ff49.csv Banks Insur,Fin,RlEst,Util crv2:date:4
target/release/nlpopt fit lbfgsb data/ff49.csv Banks Insur,Fin,RlEst,Util
target/release/nlpopt fit slsqp data/ff49.csv Banks Insur,Fin,RlEst,Util
target/release/nlpopt fit ip data/ff49.csv Banks Insur,Fin,RlEst,Util
target/release/nlpopt variance data/ff49.csv Banks date
```

`fit METHOD FILE RESPONSE PREDICTORS [SE]` reads headered CSV or a `.json` array of objects. Separate predictor names with commas. Empty fields, absent JSON keys, null, `.`, `NA`, `NaN` and `N/A` trigger listwise deletion on selected columns. Other malformed numbers and infinities fail. The output includes the number dropped, retained rank, condition number on that subspace, coefficients, RMSE in response units and the solver residual in transformed coordinates.

The thin SVD keeps singular values above the largest singular value times the row count times machine epsilon. The solver works in orthogonal coordinates for unrestricted fits and retains the original coefficients for constrained fits. Rank loss gives a minimum-norm unrestricted solution. Constrained coefficients may be nonunique. The CLI requires more complete rows than coefficients.

### Inference

Only full-rank unrestricted fits support standard errors. Omit the final argument to skip inference.

| Argument | Computation |
| --- | --- |
| `hc0`, `hc1`, `hc2`, `hc3` | Sandwich estimates with raw, degrees-of-freedom, leverage or squared leverage-denominator corrections |
| `hac:L` | Bartlett weights through lag L, in retained input order, without a small-sample multiplier |
| `crv1:key`, `crv2:key`, `crv3:key` | One-way clustered scores with finite-sample scaling, inverse square-root adjustment or leave-cluster-out adjustment |
| `bootstrap:B` | Standard deviation over B independent row-pairs resamples with replacement, seed 0 in the locked build |

An optional byte prefix groups dates by year, as in `crv3:date:4`. For G groups, n rows and p coefficients, the CRV1 variance factor is G(n−1)/((G−1)(n−p)). CRV2 uses the identity working model. CRV3 centers on the full estimate and scales by (G−1)/G. See the [cluster jackknife formulas](https://arxiv.org/pdf/2205.03288). Singular leverage adjustments and rank loss in a bootstrap draw are errors. The pairs bootstrap assumes independent rows. HAC does not reconstruct missing time periods.

## Nonlinear log-variance smoothing

`variance FILE RETURN DATE` groups by the first four digits of the date and preserves input order within each year. Supply chronological rows. For each year let $m$ be the mean squared return, $y_t=r_t^2/m$ and $z_t$ the log variance relative to $m$. Newton-CG minimizes the penalized objective

$$
\sum_t (z_t + y_t e^{-z_t} + z_t^2/2) + \tfrac12\sum_{t>1}(z_t-z_{t-1})^2.
$$

The output includes $m$ and the fitted path $z$. The fitted daily variance is $m e^{z_t}$. Both penalties have unit weight. This retrospective smoother uses the full year, including the partial 2026 window. It cannot serve as a real-time forecast.

## Same-host benchmark

One timed pass computes the first Newton-CG step from zero for **1,323 industry-year windows**, covering all 330,652 returns. The gradient is $1-y$ and the Hessian is $\mathrm{diag}(1+y)+D^TD$ for first differences $D$. Each step stays inside radius 100. The stopping threshold is an absolute CG residual norm of 1e−12. Verification separately runs every nonlinear fit to convergence.

<!-- kernel -->
| Engine | Median ms | Time / Rust | Max abs. vs Rust | Max abs. vs banded | Max residual 2-norm | Sum diff. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rust | 15.434 | 1.000× | 0.000e+00 | 1.245e-13 | 9.982e-13 | 0.000e+00 |
| Clang C | 15.738 | 1.020× | 0.000e+00 | 1.245e-13 | 9.982e-13 | 0.000e+00 |
| NumPy | 213.689 | 13.845× | 1.088e-13 | 1.407e-13 | 1.001e-12 | 0.000e+00 |
| SciPy CG | 357.081 | 23.135× | 1.157e-13 | 1.381e-13 | 1.004e-12 | 0.000e+00 |
<!-- /kernel -->

[Raw measurements, versions and checksums](benchmarks/results.json). Medians cover nine single-thread passes after two warmups on an Apple M5 Max. The ratio divides each median by the Rust median. Timing excludes process startup, input preparation, matrix assembly and output. Rust and Clang C use equal eight-lane partial sums, reusable buffers, native CPU targeting and strict floating-point reductions. NumPy uses vector operations per window. SciPy uses CSR conjugate gradients. Rscript was absent from PATH on the measurement host.

The verifier compares every coordinate to Rust and an independent SciPy banded direct solve, checks residuals and sums, and compares the exact Rust and C output bytes by SHA-256. The direct solve serves as an accuracy check. These timings cover the CG step only. They do not establish end-to-end speedups over other nonlinear solvers or specialized tridiagonal methods.

## Local verification

Run `./scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and uv. It reruns all measurements and checks the committed tables without rewriting them. Use `NLP_RECORD=1 ./scripts/verify.sh` to replace the measurements and both tables. Set `NLP_PYTHON` to a Python 3.12 interpreter with NumPy, SciPy, pandas and statsmodels. Otherwise the script uses the staged environment when available or resolves dependencies with uv.

The original Rosenbrock examples remain available as `target/release/nlpopt METHOD [x0 y0]`. Choose `ip` or `slsqp` for the unit disk, `lbfgsb` for x ≤ 0.8, or `trust` for the unconstrained problem. The default start is (0, 0).

## Limits

These are local methods. First-order convergence can occur at a saddle, and a stall does not certify infeasibility. Scale variables and constraints before solving. Sparse LDLᵀ uses natural ordering without numerical pivoting. The filter tries one second-order correction per iteration. SLSQP stores dense matrices. L-BFGS-B accepts Armijo decrease at a feasible step limit. The CLI materializes the selected design and loads JSON arrays in memory. Use the library for custom objectives.

[MIT license for the code](LICENSE)
