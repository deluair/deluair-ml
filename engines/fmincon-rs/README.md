# fmincon-rs

Continuous constrained optimization in Rust. The Rust core exposes a C ABI and a NumPy adapter. The CLI solves quadratic programs and fits linear models from CSV and JSON.

## Methods

All arrays use row-major `f64` storage. Supply the first `eq` constraint rows as equalities and the rest as upper inequalities. Infinite bounds are allowed.

| Rust entry point | Model and algorithm |
| --- | --- |
| `fmincon` | Minimize $f(x)$ under $c_E(x)=0$, $c_I(x)\le0$ and box bounds. Choose a primal-dual interior point method or line-search SQP. Both accept the exact Lagrangian Hessian, Powell-damped BFGS or SR1. |
| `lsqnonlin` | Minimize $\frac12\lVert r(x)\rVert_2^2$ in a box. Coleman–Li reflective trust region or projected Levenberg–Marquardt, with Givens QR. |
| `fsolve` | Same steps as nonlinear least squares. Success requires $\lVert r\rVert_\infty$ within tolerance. |
| `quadprog` | Minimize $x^T Hx/2+g^T x$ for symmetric positive semidefinite $H$, linear constraints and bounds. Primal active set or Mehrotra predictor-corrector. |
| `lsqlin` | Thin SVD with rank cutoff ε max(m,n) σ₁. Unrestricted fits use the pseudoinverse. Constrained fits retain the original coefficients and introduce residual variables in the singular vector basis. |
| `Isotonic::project` | Least-squares projection onto a nondecreasing sequence. |
| `budget_kkt` | Batched equality-constrained systems with one unit budget and a positive definite Hessian. |

Interior steps eliminate inequality slacks $s$ and multipliers $z$ to form $H+J_I^T\operatorname{diag}(z/s)J_I$. The affine step estimates centering for the second-order correction. SQP solves a convexified quadratic model of each linearization and backtracks on an absolute constraint penalty. Reflective steps scale coordinates by the square root of the distance to the bound in the downhill direction and compare truncated, reflected and Cauchy steps.

## Rust

Use `fmincon-core` from `crates/fmincon-core`. This example solves $x^2=2$ with a nonnegative bound.

```rust
use fmincon_core::{fsolve, Bounds, LeastMethod, Options, Status};

fn main() {
    let sol = fsolve(
        |x, r, j| {
            r[0] = x[0] * x[0] - 2.0;
            j[0] = 2.0 * x[0];
        },
        &[1.0], 1,
        Bounds { lower: &[0.0], upper: &[f64::INFINITY] },
        LeastMethod::Reflective, Options::default(),
    );
    assert_eq!(sol.status, Status::Converged);
    assert!((sol.x[0] - 2.0_f64.sqrt()).abs() < 1e-8);
}
```

For NLP implement [Problem](crates/fmincon-core/src/nlp.rs). Fill every gradient, constraint and Jacobian entry. Exact mode requires the Hessian of $f+\lambda^T c$. Inspect `status`, `optimality` and `violation` before using the result.

## CLI and bindings

Build with `cargo build --release`. The QP CLI accepts `active` or `ip`. Supply whitespace-separated `n m eq H g A b lower upper x0` on stdin, with $m$ linear rows and $n$ variables. This example returns weights of 0.75 and 0.25.

```sh
echo '2 1 1  2 0 0 2  -2 0  1 1  1  0 0  0.75 1  0.5 0.5' | target/release/fmincon-cli active
```

Link against `fmincon_core` using [fmincon.h](bindings/fmincon.h). The [Python adapter](bindings/fmincon.py) loads the release library or the path in `FMINCON_LIB`.

```python
from bindings.fmincon import solve

fit = solve("lm", [1.0], lower=0, r=1,
            fun=lambda x: ([x[0]**2 - 2], [[2*x[0]]]))
assert fit.success
```

Python methods are `active`, `ip`, `linear-active`, `linear-ip`, `trf`, `lm`, `root-trf`, `root-lm`, `barrier` and `sqp`. Use `matrix, vector` for quadratic or linear objectives, `a, b, eq` for linear constraints. NLP callbacks return `(value, gradient, constraints, jacobian)`. Pass `m`, `eq` and optionally `hessian="sr1"` or a callable accepting `(x, multipliers)`.

### Fitting CSV and JSON records

```sh
target/release/fmincon-cli fit data/gsw.csv.gz SVENY05 SVENY01 SVENY10
target/release/fmincon-cli nnls data/gsw.csv.gz SVENY05 SVENY01 SVENY10
```

Supply the response first and predictors in coefficient order. `fit` allows either sign and `nnls` requires nonnegative coefficients. Neither adds an intercept. Input can be headered CSV or a `.json` array of objects with the same field names. Both support gzip. The reader skips rows with missing selected fields, including JSON null, empty cells, `NA`, `N/A`, `NaN` and `.`. Other malformed values and infinities fail. The JSON output includes observation counts, coefficients, half the residual sum of squares and the optimality residual.

For unrestricted linear models, `bindings.fmincon.linear_inference(A, b, kind="HC3")` returns the Rust fit with residuals, leverage, covariance and standard errors. Choose `HC0` through `HC3`, Bartlett `HAC` with `lags` in observation order, or `CRV1` through `CRV3` with one cluster label per row in `groups`. CRV2 uses the inverse square root of the cluster residual maker. CRV3 uses leave-cluster-out deviations from the full fit with the (G−1)/G correction. The `bootstrap` option resamples independent pairs with replacement and accepts `draws` and `seed`.

## Treasury yield results

The [Federal Reserve extract](data/MANIFEST.md) spans 1961-06-14 through 2026-12-18. It contains 383,792 fitted zero-coupon yields across 17,093 dates. We excluded 751 dates with no yields from both kernels.

| Daily nondecreasing fit | Result |
| --- | ---: |
| Curves with observations | 16,342 |
| Curves with at least one downward adjacent step | 8,832 |
| RMS adjustment over observed yields | 9.9245 bp |
| Largest absolute adjustment, 1980-03-17 | 289.6307 bp |

The fit minimizes the sum of squared changes subject to nondecreasing yields by maturity. It measures the effect of imposing that shape. An inverted yield curve is economically possible.

A separate no-intercept fit of the five-year yield uses 13,806 complete dates and skips 3,287. Both coefficients are positive, so imposing nonnegativity leaves the solution unchanged.

| Predictor | Coefficient | HC3 SE | HAC SE, 5 lags | CRV1 SE, calendar year |
| --- | ---: | ---: | ---: | ---: |
| SVENY01 | 0.37387548 | 0.00179104 | 0.00434934 | 0.02238823 |
| SVENY10 | 0.62468407 | 0.00155376 | 0.00377823 | 0.01988312 |

## Same-host kernel benchmark

[Recorded run](benchmarks/results.json) on Apple M5 Max, 2026-12-31 UTC. One thread, one warmup and 9 timed passes. Each median covers the full history. Speedup is the engine median divided by the Rust median.

| Workload | Engine | Median ms | Rust speedup | Max absolute error | Checksum difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 16,342 curve fits | Rust | 0.462791 | 1.00× | 5.33e-15 | 0 |
| 16,342 curve fits | Clang | 0.572000 | 1.24× | 7.11e-15 | 0 |
| 16,342 curve fits | SciPy | 29.780958 | 64.35× | 0 | 0 |
| 16,090 KKT solves | Rust | 0.212875 | 1.00× | 1.99e-13 | 0 |
| 16,090 KKT solves | Clang | 0.225000 | 1.06× | 1.99e-13 | 0 |
| 16,090 KKT solves | NumPy | 7.628292 | 35.83× | 0 | 0 |

### Measurement protocol

- Rust and C solve each daily order-constrained least-squares problem with the pool-adjacent-violators algorithm. Rust first collapses descending runs. SciPy calls `optimize.isotonic_regression` once per date and concatenates the results. Its Python loop, dispatch and result allocation are timed.
- The rolling QP minimizes the variance of a linear combination of yield changes with weights summing to one. Short positions are allowed. Each window contains 252 consecutive observed changes in 1–7 year yields, measured in basis points. The Hessian is the sample covariance plus a diagonal ridge of 1 bp². The budget row makes each KKT matrix 8×8.
- Rust uses four-system blocks and C uses individual systems. Both use symmetric LDLᵀ elimination. NumPy calls batched `linalg.solve` once per pass. Rust uses `-C target-cpu=native` and Clang uses `-O3 -mcpu=native` on this host. File reads, covariance construction, process startup and output serialization are outside the timers.
- Errors are measured against SciPy for the curves and NumPy for the systems. The gate checks every fitted yield, weight and multiplier plus a weighted checksum at absolute tolerance `1e-10`. The JSON includes raw timings, input and output hashes, compiler versions and the checksum formula. Rscript was unavailable on this host. MATLAB and Stata were not measured.

Run `./scripts/verify.sh` with Rust, rustfmt, Clippy, Clang, Python 3.11 or newer, NumPy 2, SciPy and statsmodels. Set `PYTHON` to the interpreter path if needed. The local gate repeats both benchmarks and checks the saved results and tables without replacing the recorded timings. Use `./scripts/verify.sh --record` to refresh the JSON and tables together. No hosted CI is configured.

## Limits

- Timings apply to these two specialized kernels. They do not measure complete general-purpose optimizers. Small native timing differences can change with host load.
- Smooth local optimization requires analytic derivatives. SQP can try a bounded feasibility fit if the linearized QP fails. Neither solver provides a global optimum, infeasibility or unboundedness certificate.
- QP Hessians must be symmetric and positive semidefinite. A scaled Cholesky check tolerates roundoff near zero eigenvalues. The linear fit computes a dense thin SVD. Only unrestricted fits guarantee the minimum-norm choice among tied solutions. Nonlinear least squares uses damped, unpivoted QR.
- KKT assembly and model storage remain dense. Sparse LU allocates for fill. Large sparse models may exceed memory. The blocked budget kernel accepts orders 2–32 and requires a positive definite primal block.
- The covariance estimators apply to unrestricted full-rank OLS. Active constraints, nonlinear inference and resampling dependent data require separate methods.

[Validation ledger](docs/CODEBASE_LEDGER.md) · [MIT license](LICENSE)
