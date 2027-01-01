# mgcv-rs

Penalized generalized additive models in Rust. The library fits additive, tensor-product and graph smooths, selects one smoothing weight per penalty and predicts with simultaneous posterior bands. MIT licensed. The core depends on `libm`. The CLI adds CSV and JSON parsers.

## Fit a model

```sh
cargo build --release --locked --bin mgcv-cli
target/release/mgcv-cli gaussian reml cr:0:10 --columns=Banks,Fin --input=data/ff49.csv
target/release/mgcv-cli gaussian reml linear:0 --se=hac:5 --columns=Banks,Fin --input=data/ff49.csv
target/release/mgcv-cli gaussian reml 'te=bs:0:6+cr:1:5' --columns=Banks,Fin,Oil --input=data/ff49.csv --lambda=0.001,0.001
```

Use `--columns` to select named CSV fields in model order. The first is the response. Cox needs time and a failure indicator (1 for failure, 0 for censored) first. For clustered inference put the cluster ID last, after all predictors. Predictor indices start at zero. Without `--columns`, CSV must be headerless. Input defaults to stdin.

Use `--json` or an input path ending in `.json` for an array of arrays, or an array of objects with `--columns`. For example, the following fits a model to the same returns using JSON on stdin.

```sh
python3 -c 'import csv,json,sys; json.dump(list(csv.DictReader(open("data/ff49.csv"))),sys.stdout)' |
  target/release/mgcv-cli gaussian reml bs:0:12 --json --columns=Banks,Fin --se=hc3
```

The CLI omits records with a missing selected field, JSON null, an empty value, `.`, `NA`, `N/A`, `NaN` or `null`. Use `--strict` to reject them. Malformed numbers, infinities, inconsistent widths and unknown names fail. The Rust API requires complete finite columns.

JSON output includes the coefficients, standard errors, selected smoothing weights, criterion, scale, retained and omitted counts, design groups, rank after accounting for penalties, alias count, effective degrees of freedom (EDF), residual degrees of freedom and outer iterations. Supply one positive weight per penalty in term and margin order with `--lambda`. Choose `reml`, `ml` or `gcv`. Newton is the default optimizer. Use `--bfgs` for BFGS.

| Term syntax | Construction |
|---|---|
| `linear:0` | Centered linear effect |
| `re:0:27` | Independent random intercepts for integer levels 0 through 26 with an identity penalty |
| `tp:0,1:20` | Order-two thin plate, truncated radial eigenbasis with affine null space |
| `cr:0:10`, `cc:0:10` | Natural or periodic cubic interpolant on distinct-value quantiles |
| `bs:0:10` | Open uniform cubic B-splines with integrated squared curvature |
| `te=cr:0:5+bs:1:6` | Row-wise tensor product, one penalty per margin |
| `ti=cr:0:5+bs:1:6` | Product of centered margins for use with main effects |
| `mrf:0:3:0-1,1-2` | Three zero-based levels with undirected graph Laplacian penalty |

The final spline integer gives the dimension before centering. Cyclic endpoints come from the training range. Families are `gaussian`, `binomial` (binary), `poisson`, `nb:theta`, `tweedie:power:dispersion` (1 < power < 2), `gamma:shape`, `beta:precision` (open unit interval), `cox` (Breslow ties) and `quantile:tau:scale:smoothing` (extended log-F loss).

### Rust

Use `mgcv-core` from `crates/mgcv-core`. Training predictors are columns. Prediction inputs are rows in training order.

```rust
use mgcv_core::{fit, Band, Family, Options, Term};

fn envelope(columns: &[Vec<f64>], y: &[f64], grid: &[Vec<f64>]) -> Result<Band, String> {
    let terms = [Term::Cr(0, 10), Term::Linear(1)];
    let model = fit(columns, y, None, &terms, Family::Gaussian, &Options::default())?;
    model.simultaneous(grid, 0.95, 10_000, 42)
}
```

`predict_link` gives the linear predictor. `predict` returns the inverse link, relative hazard for Cox or fitted location for quantile regression. Bands use the requested empirical quantile of the maximum absolute standardized deviation over the supplied grid, simulated from the conditional Gaussian coefficient posterior on the link scale.

## Estimation

For log weights ρ, let S = Σ exp(ρⱼ) Sⱼ. Each PIRLS step solves
**H Δ = ∇ℓ − Sβ**, where **H = −∇²ℓ + S**. Backtracking controls the penalized likelihood. Gaussian fits reuse centered cross-products.

The [Wood likelihood approach](https://doi.org/10.1111/j.1467-9868.2010.00749.x) uses the penalty range and null space separately. REML adds ½(log det H − log det⁺ S) to the negative penalized log likelihood with the integration constant for unpenalized directions. ML restricts the information determinant to the penalty range. Gaussian scale is profiled. Other families use a Laplace approximation. Newton differentiates the converged score implicitly through fourth-order likelihood derivatives. BFGS uses the same analytic gradient. GCV minimizes n times deviance divided by (n − edf)², with edf = p − tr(H⁻¹S).

### Inference and rank

The fitter rotates into the common penalty null space and its complement. Streaming Givens updates and column-pivoted QR on the equilibrated triangular factor identify redundant unpenalized directions. Dropped directions have zero coefficients in rotated coordinates. A positive penalty can identify a direction even when the data alone cannot.

`fit_with_inference` accepts an `Inference` value. `Model::standard_errors()` uses the selected covariance. The posterior covariance and simultaneous bands remain separate. All methods condition on the chosen smoothing weights. The sandwich uses individual observations on the training grid, including when the likelihood was grouped.

| CLI option | Computation |
|---|---|
| `--se=posterior` | Default inverse penalized information times scale |
| `--se=hc0`, `hc1`, `hc2`, `hc3` | Score sandwich, sample correction n/(n − EDF), or division of squared scores by 1 − leverage or its square |
| `--se=crv1`, `crv2`, `crv3` | One-way clusters. CRV1 uses G/(G − 1) × (n − 1)/(n − EDF). CRV2 and CRV3 apply inverse square-root and inverse cluster leverage corrections. CRV3 multiplies by (G − 1)/G. |
| `--se=hac:5` | Bartlett kernel through five lags in retained input order, without a sample correction |
| `--se=bootstrap:999:42` | One-step Rademacher score multiplier bootstrap with 999 draws and seed 42 |

For nonlinear models the corrections use local observed curvature. Cluster deletion and leverage adjustments require estimable designs. Cox supports posterior inference only.

The [data manifest](data/MANIFEST.md) records the October 2026 CRSP vintage, dates, units and checksums for the [49 industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). The following estimates describe contemporaneous associations.

<!-- measurements -->
## Daily industry returns

Each regression uses 6,748 dates. The slope gives the change in the industry's daily return in percentage points associated with a one percentage point increase in the same day's `Fin` return. The last column comes from a separate natural cubic GAM with ten basis functions.

| Response | Daily arithmetic mean (%) | Linear slope | HAC SE (5 lags) | REML GAM EDF |
|---|---:|---:|---:|---:|
| Banks | 0.04396 | 0.846839 | 0.019726 | 8.1432 |
| Insur | 0.04435 | 0.598247 | 0.019329 | 7.1620 |
| Oil | 0.05300 | 0.521211 | 0.028233 | 7.7334 |

## Same-host kernel measurements

Apple M5 Max (macOS-27.3.1-arm64-arm-64bit, arm64). Each run processes 330,603 industry-date pairs, including 172,973 positive next-day returns. The table compares nine in-process calls per implementation after two warmups. Speedup is reference median divided by Rust median for the same basis width.

| Columns | Engine | Median (ms) | Speedup | Max abs. diff vs Rust | Max abs. error vs fsum |
|---:|---|---:|---:|---:|---:|
| 32 | Rust cubic spans | 0.663208 | 1.00× | 0 | 2.274e-12 |
| 32 | Clang cubic spans | 0.914708 | 1.38× | 0 | 2.274e-12 |
| 32 | NumPy dense matmul | 5.166417 | 7.79× | 4.093e-12 | 4.775e-12 |
| 32 | SciPy dense DSYRK | 4.796875 | 7.23× | 4.093e-12 | 4.775e-12 |
| 32 | SciPy sparse CSR | 11.251125 | 16.96× | 4.093e-12 | 4.775e-12 |
| 32 | NumPy cubic spans | 9.023625 | 13.61× | 6.821e-13 | 2.501e-12 |
| 64 | Rust cubic spans | 0.464125 | 1.00× | 0 | 9.095e-13 |
| 64 | Clang cubic spans | 0.571208 | 1.23× | 0 | 9.095e-13 |
| 64 | NumPy dense matmul | 12.036042 | 25.93× | 2.501e-12 | 2.615e-12 |
| 64 | SciPy dense DSYRK | 9.785125 | 21.08× | 2.501e-12 | 2.615e-12 |
| 64 | SciPy sparse CSR | 11.377209 | 24.51× | 2.501e-12 | 2.615e-12 |
| 64 | NumPy cubic spans | 8.584166 | 18.50× | 3.411e-13 | 9.095e-13 |

Maximum absolute difference across all engine pairs and entries was 4.09273e-12.
R was unavailable on PATH during this run.
<!-- end measurements -->

The [raw runs, versions, hardware and SHA-256 checksums](benchmarks/results.json) cover the first Bernoulli PIRLS information matrix and score. The predictor is today's industry return, transformed to a pooled midrank scaled to [0, 1]. The response is one when the same industry's next trading-day return is positive. All available adjacent dates enter once per industry. Ranks use the full sample, so the exercise measures computation and carries no out-of-sample forecasting claim.

The clock covers the lower triangle of XᵀWX and Xᵀs at η = 0, before centering or penalization. Both native kernels process the same four active cubic values and span offset in 8,192-row blocks on one thread. Rust uses native CPU code generation and Clang uses `-O3 -mcpu=native` on Arm. Python includes dense products, sparse CSR and span reductions with one BLAS thread requested. Compilation, file I/O, basis construction, process startup, smoothing selection and full fit time are excluded. The harness checks every entry against `math.fsum` and every pair of outputs to absolute tolerance 1e-10. Separate full fits at fixed λ = 0.01 check the penalized scores using SciPy splines and independent curvature quadrature.

Run `./scripts/verify.sh` locally with Rust, Clippy, rustfmt and Clang. It uses Python 3.11+ with NumPy, SciPy, scikit-learn and statsmodels, or resolves them with uv. The gate regenerates the JSON and both tables. It includes an R cross-product reference when `Rscript` is on PATH. A repeated Wisconsin panel checks discretization beyond one million rows separately from the timed data.

## Limits

- Training columns and indices reside in memory. CSV streams into columns. JSON loads the whole input. `--grid=0:256` rounds predictor zero to 256 equally spaced values before grouping independent observations. Graph and random-effect levels cannot be gridded. Cox keeps risk-set order. Prediction evaluates the original continuous basis.
- `--chunk=4096` controls design batches. Large independent fits with at least 131,072 design groups and up to 64 coefficients use up to four scoped workers. Single B-spline fits exploit local support. Penalties and factorizations remain dense with quadratic storage and cubic solve cost. Each term allows up to 1,024 raw columns. Thin plates use one to three predictors and at most max(128, k) distinct training sites.
- The optimizer searches log weights within ±24 of a penalty-specific scale. It can converge to a local optimum. Family nuisance parameters are fixed except for Gaussian scale. The multiplier bootstrap uses a linearization and does not refit smoothing weights.
- There is no R formula parser, general mixed-effects correlation model or automatic negative-binomial dispersion estimation. Direct fit equivalence with R mgcv and SAS GAMPL remains unverified.
