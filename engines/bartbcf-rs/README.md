# bartbcf-rs

Rust tree ensembles for regression, binary outcomes, right-censored survival and heterogeneous treatment effects. The core uses `libm` for special functions. Independent seeded chains share the binned design and run on scoped threads.

## Fitting a causal forest

Add `bartbcf-core = { git = "https://github.com/deluair/bartbcf-rs" }` under Cargo dependencies. Pass finite, row-major covariates. Standardize continuous outcomes to match the default prior scales. Multiply treatment contrasts by the original outcome standard deviation to restore their units.

```rust
use bartbcf_core::{Config, Data, Family, Interval, fit};

fn estimate(x: &[f64], y: &[f64], z: &[f64], propensity: &[f64],
            subgroup: &[usize]) -> Result<[Interval; 3], &'static str> {
    let data = Data { x, y, family: Family::Bcf { z, propensity }, cluster: None };
    let cfg = Config { chains: 4, burn: 500, draws: 1000, ..Config::default() };
    let draws = fit(data, cfg)?;
    Ok([draws.ate(0.95)?, draws.cate(0, 0.95)?, draws.subgroup(subgroup, 0.95)?])
}
```

`fit_at(data, cfg, Some(rows))` retains predictions only for supplied rows. Append the propensity to each BCF prediction row. Predictions set the group intercept to zero. In-sample draws include it. Use `Draw::response` for probabilities, survival at a positive time, or the conditional mean.

## 401(k) eligibility and net financial assets

The [1991 SIPP extract](data/MANIFEST.md) contains 9,915 observations. The outcome is net total financial assets (`net_tfa`). Treatment is eligibility (`e401`), which is distinct from participation (`p401`). These are unweighted sample statistics in the original asset units.

| Eligibility | Rows | Mean | Median |
|---|---:|---:|---:|
| Ineligible | 6,233 | 10,788.04 | 145.00 |
| Eligible | 3,682 | 30,347.39 | 9,122.50 |

| Eligible minus ineligible | Estimate | Uncertainty |
|---|---:|---|
| Difference of sample means | 19,559.34 | Descriptive |
| Linear adjustment | 5,896.20 | HC3 standard error 1,529.79 |
| BCF sample ATE | 8,401.73 | 95% posterior interval [6,063.45, 10,657.50] |

The raw gap falls substantially after adjustment. The linear model fits a common eligibility coefficient. BCF averages a separate treatment function over the observed covariates in every draw. Both use the nine controls below. A logistic fit on those controls supplies the prognostic forest with propensities ranging from 0.0968 to 0.9757. The analysis assumes the controls are appropriate for adjustment. Neither selection into eligibility nor limited overlap is ruled out by these results.

```sh
cargo build --release --locked
cols=net_tfa,e401,age,inc,educ,fsize,marr,twoearn,db,pira,hown
target/release/bartbcf adjust --input data/sipp1991_401k.csv --columns "$cols"
target/release/bartbcf bcf --input data/sipp1991_401k.csv --columns "$cols" \
  --estimate-propensity --standardize --summary --chains 4 --burn 200 --draws 400 --seed 1
```

Each chain uses five grow-from-root warmup sweeps, 200 discarded backfitting sweeps and 400 retained draws. The ATE has raw split R-hat 1.0015, estimated effective sample size 642.55 and Monte Carlo standard error 46.62. These diagnostics describe the ATE only. [Raw results](benchmarks/results.json) include the invocation and independent numerical checks.

## Input and output

Use `--input PATH` or stdin. CSV accepts quoted fields. Use `--columns` to select and order named fields from a header. Without it, supply headerless numeric rows. JSON accepts an array of row arrays, or an array of objects with `--columns`. Select JSON with a `.json` extension or `--format json`.

| Mode | Leading fields, in order |
|---|---|
| gaussian | outcome |
| probit, logit | binary outcome |
| survival | positive time, event (1 observed, 0 censored) |
| bcf | outcome, binary treatment, propensity strictly inside (0, 1) |
| bcf --estimate-propensity | outcome, binary treatment |
| adjust | outcome, binary treatment |

After the leading fields, insert an integer group ID if using `--cluster`, then one or more numeric covariates. The CLI maps group labels to dense IDs. Empty fields, NA, N/A, NaN, a single dot and null are errors by default. `--drop-missing` removes incomplete rows and reports the count. JSON missing values should be `null`. Output row numbers refer to retained rows. Encode categorical features before fitting.

`--standardize` centers and divides Gaussian or BCF outcomes by their population standard deviation and restores output units. `--variance-trees N` models conditional precision for Gaussian, survival and BCF fits. `--xbart` retains approximate grow-from-root draws. Tree controls include `--trees`, `--effect-trees`, `--depth`, `--cuts`, `--min-leaf` and `--mtry`.

The sampler emits chain-major CSV with zero-based chain, draw and row indices, latent baseline, treatment effect (blank outside BCF) and conditional standard deviation (unit scale marker for binary links). Survival parameters use log time. BCF writes an ATE summary to stderr or, with `--summary`, only JSON to stdout.

### Linear reference

`adjust` uses the SVD to identify estimable control directions and QR to orthogonalize them. It includes an intercept, projects treatment off the controls and rejects an absorbed treatment. The JSON gives the adjusted coefficient, design rank and HC0–HC3 standard errors. Optional estimators are independent of BCF posterior intervals.

- `--cluster` returns CR1 with group and residual degrees-of-freedom corrections, identity-target CR2 and CR3 with (G−1)/G scaling around the full-sample estimate. Singular leverage blocks are rejected.
- `--hac L` uses Bartlett weights through lag L in input order without a small-sample correction. Supply a time-ordered series.
- `--bootstrap B` returns the sample standard deviation of B independent row-pairs bootstrap coefficients, using `--seed`. A resample that loses identification fails the calculation. This option assumes independent rows even when cluster standard errors are requested.

## Samplers

- [Bayesian backfitting](https://arxiv.org/abs/0806.3286) removes one tree at a time. For partial residuals r, precision w and design multiplier a (1 or treatment), let W = Σwa² and S = Σwar. With prior precision λ, the leaf log marginal up to common terms is ½[S²/(λ+W) − log(1+W/λ)]. Draw leaves from N(S/(λ+W), 1/(λ+W)). Grow, prune, change and parent-child swap use collapsed Metropolis-Hastings with reverse proposal counts. Split probability is α/(1+depth)^β up to a depth cap. Rules are uniform on a fixed global cut grid with undersized leaves rejected.
- [XBART](https://arxiv.org/abs/2002.03375) samples a split or stop at each node using child marginal likelihoods and depth odds. Reusable histograms scan distinct-value bins. Optional `mtry` samples variables without replacement using Dirichlet weights from other trees' split counts. Defaults run five root-growth sweeps before discarded MH burn-in.
- [BCF](https://arxiv.org/abs/1706.09523) fits Y = μ(x, π̂) + Zτ(x) + b[group] + ε. Only the prognostic forest sees π̂. The effect forest defaults to fewer, shallower trees and half the ensemble prior standard deviation. Each forest divides its prior variance equally among trees. Gaussian group intercepts share a learned precision.
- Probit uses truncated normals and logit uses Pólya-Gamma augmentation. Log-normal accelerated failure time models impute censored log times above the censoring threshold. Base noise and group precisions have Gamma(shape 2, rate 1) priors. With K variance trees, residual precision multiplies the base by K positive leaf factors with independent Gamma(2K, 2K) priors and conjugate updates.

## Local verification and performance

Run `./scripts/verify.sh` with Rust, Clang and Python with NumPy, SciPy, statsmodels and scikit-learn. Set `PYTHON` to select an interpreter. The script also supports the staged scientific environment and a uv fallback. All gates run locally. Use `./scripts/verify.sh --record` to replace the measurements in [benchmarks/results.json](benchmarks/results.json).

### Gaussian root split scoring

The [French daily portfolio panel](data/MANIFEST.md) supplies 6,748 trading days for 49 industries. Each within-industry window pairs 16 lagged returns with the following eight daily returns. This yields 329,525 industry-days, including overlapping windows. The workload measures numerical throughput and makes no forecasting claim.

One batch scores 32 cut points per lag for each of eight responses, producing 4,096 scores. Targets use integer basis points divided by 256 for exactly representable sums. The unit-weight likelihood uses prior precision 16 and minimum leaf size five. Rust and C use 512-row blocks, column-major bins and four accumulators per bin. NumPy uses weighted bincount with SciPy log1p. All three precompute bins and cumulative counts. Timings exclude compilation, process startup, input and setup.

Apple M5 Max, macOS arm64, 2026-12-31. Each engine ran single-threaded in process with one warmup and nine timed batches.

| Engine | Median ms | Time / Rust | Max absolute error vs Rust |
|---|---:|---:|---:|
| Rust release, native CPU | 4.632750 | 1.0000× | 0 |
| Clang `-O3 -mcpu=native -ffp-contract=off` | 4.645000 | 1.0026× | 0 |
| Python / NumPy / SciPy | 72.823458 | 15.7193× | 0 |

All three score vectors share SHA-256 `91a571f31754fe739c86e66cebdcde74643f2ceb18c5f2ea2bb43a2db0f671b9` over little-endian doubles. The harness also checks the batched Rust scores against the general XBART histogram routine. Rust and Clang are effectively tied. Rscript was unavailable on this host. These timings cover the public `RootScan<8>` kernel only. Full sampler speed against dbarts, BART, bcf and stochtree remains unmeasured.

The separate SIPP validation compares the exposure coefficient with an exact rational solve of the integer normal equations. Rust differs by 2.73 × 10⁻¹². The statsmodels floating-point coefficient differs from Rust by 2.58 × 10⁻¹⁰, above the kernel tolerance. The largest HC0–HC3 difference is 1.03 × 10⁻¹¹ or less.

## Inference limits

Intervals use the actual joint draws. The library first averages τ over the requested rows in each draw, then sorts and trims an equal integer count from both tails. This preserves dependence across rows. Finite MCMC draws introduce Monte Carlo error. `Posterior::diagnostics(&[])` summarizes the ATE, or pass row indices for a subgroup. The raw split-chain calculation uses an initial monotone sequence of paired autocorrelations and caps ESS at the available even draw count. Short or constant chains can yield unavailable diagnostics. Check individual effects, mixing and prior sensitivity separately.

Retained XBART sweeps are approximate. Causal interpretation requires overlap, consistency and conditional exchangeability. Propensities are fixed during sampling, including estimates from the optional in-sample logistic model. Separation or a failed solve stops estimation. Survival assumes conditionally independent right censoring. Panel effects are random intercepts with no serial correlation model. No coverage study is included. Stored draws scale with rows × chains × draws, even with CLI summary output. Use library prediction rows to limit storage. See the [verification ledger](docs/CODEBASE_LEDGER.md).
