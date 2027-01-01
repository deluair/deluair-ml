# conformal-rs

Rust library and CLI for prediction intervals, rolling calibration and individual treatment-effect bounds. Bring held-out predictions from a fitted learner or fit least squares from a table. The [empirical inputs](data/MANIFEST.md) and [local benchmark record](benchmarks/results.json) are included.

## Empirical results

### Household financial assets

[1991 SIPP 401(k) sample](data/MANIFEST.md), 9,915 observations. The source is sorted by eligibility. The [replication script](benchmarks/empirical.py) permutes rows once with NumPy `default_rng(2021)`, then uses 5,000 for training, 2,500 for calibration and 2,415 for evaluation. Both methods target 90% coverage of net financial assets using age, education, family size, marital status and eligibility.

| SIPP method | Covered / holdout | Coverage | Mean width (USD thousands) |
|---|---:|---:|---:|
| Split OLS | 2,154 / 2,415 | 89.19% | 87.241 |
| CQR | 2,166 / 2,415 | 89.69% | 81.230 |

CQR covered 12 more observations with narrower intervals on average. Both methods fell short of 90% on this split. The OLS fit uses an intercept and a constant conformal radius. CQR uses scikit-learn gradient boosting at the 5th and 95th percentiles (100 trees per model, depth 3, seed 2021), orders each pair of forecasts and applies a single signed correction in Rust.

**Sensitivity example.** The first held-out household (source data row 5,617) was ineligible. For eligibility minus ineligibility, the 90% observed-ITE interval in thousands of dollars was [−15.107, 104.099] at Γ = 1 and [−66.853, 155.845] at Γ = 2. The replication fits a logit for eligibility and OLS for the missing arm on training rows using the four demographic predictors, then calibrates on 954 eligible observations. Both intervals include zero. This illustrates dependence on the assumed odds bounds. The missing outcome is unobserved, so these data cannot validate individual effect coverage.

### Daily industry returns

The [French value-weighted panel](data/MANIFEST.md) has 330,652 daily returns across 49 industries and 6,748 dates. Each industry starts with 252 absolute returns. ACI centers the interval at zero, predicts before observing that day's return and updates the level with step 1/256. The evaluation spans 2001-01-02 through 2026-10-30.

| Target | Covered / issued | Coverage | Mean full width |
|---:|---:|---:|---:|
| 87.5% | 278,380 / 318,304 | 87.46% | 4.622 percentage points |

Coverage pools industry-days. It does not establish conditional coverage by industry, date or market regime.

## Usage

Build from the repository root with stable Rust supporting edition 2024.

```sh
cargo build --locked --release
bin=target/release/conformal
panel=data/ff49_daily_2000_2026.csv.gz
"$bin" --help

# Intercept-only model for Banks returns, Bartlett HAC with five lags
"$bin" ols .1 "$panel" 4000 1000 hac:5 Banks

# Same training rows, analytical leave-one-out fits, all remaining rows held out
"$bin" loo .1 "$panel" 4000 0 hc3 Banks

# Split persistence forecast using the bundled quarterly GDP series
data=benchmarks/realgdp.txt
awk 'NR>1 && NR<=64 {print $1, prev} {prev=$1}' "$data" |
  "$bin" split .125 "$(sed -n '64p' "$data")"
# 4774.835 4933.845
```

The file commands use `ols ALPHA FILE TRAIN CAL SE Y [X...]` or `loo ALPHA FILE TRAIN 0 SE Y [X...]`. Rows stay in file order. JSON output includes rank, maximum leverage, coefficients and standard errors (intercept first), holdout coverage, mean width and the first interval. Infinite values are strings. An empty interval contributes zero width.

Other methods read whitespace-separated numeric rows on stdin. Use `--file FILE col1,col2,...` before the method for rectangular input, with column names in the order shown by `--help`. For example, `--file forecasts.json y,lo,hi cqr-batch .1 2500` calibrates on the first 2,500 complete records and emits an interval for every subsequent row. EnbPI's training and forecast rows have different widths and require stdin. File-based ACI takes `aci STEP WINDOW` with columns ordered as lower, upper, outcome.

CSV requires unique headers. JSON requires an array of objects. Both support gzip. Empty fields, `.`, `NA`, `N/A`, `NaN`, `null` and absent JSON fields in selected columns cause a row to be dropped, with a count on stderr. Use JSON null or a quoted missing marker, since bare NaN is invalid JSON. Other malformed or infinite inputs fail. Dropping observations changes time spacing and can change the target population.

### Least squares and uncertainty

`Ols::fit(Design, &y)` takes an explicit design matrix. The CLI adds the intercept. Thin SVD retains singular values above ε × max(rows, columns) × σ₁. The fit uses minimum-norm coefficients and rejects predictions outside the estimated row space. Individual aliased coefficients have no unique interpretation. `Ols::jackknife` uses deleted residuals eᵢ/(1 − hᵢᵢ) and test-point influence to avoid refitting every deletion.

| SE argument | Coefficient uncertainty |
|---|---|
| `hc0`, `hc1`, `hc2`, `hc3` | Sandwich residual squares scaled by 1, n/(n − rank), 1/(1 − hᵢᵢ) or 1/(1 − hᵢᵢ)². |
| `crv1:ID` | One-way integer clusters, G/(G − 1) × (n − 1)/(n − rank) covariance adjustment. |
| `crv2:ID`, `crv3:ID` | Adjust each cluster residual by (I − Hgg) to power −1/2 or −1, respectively. Identity working model, no extra scaling. |
| `hac:LAGS` | Bartlett weights 1 − lag/(LAGS + 1) in training order, no finite-sample multiplier. |
| `bootstrap:DRAWS` | Sample standard deviation across IID pairs resamples. CLI seed 0. Fails if a resample changes rank. |

These options affect coefficient uncertainty only. They leave the conformal ranks unchanged. Adjustments requiring singular deletions fail. Dense SVD and pairs refits can be expensive on wide designs. The bootstrap does not preserve time or cluster structure.

Add `conformal-core = { git = "https://github.com/deluair/conformal-rs" }` under `[dependencies]`. For a stream of lower and upper quantile forecasts, initialize the state with past signed scores in chronological order.

```rust
use conformal_core::{Aci, Band, Interval, Result};

fn backtest(initial: &[f64], rows: &[(Band, f64)]) -> Result<Vec<Interval>> {
    let mut state = Aci::new(initial, 0.125, 1.0 / 256.0)?;
    rows.iter().map(|&(band, y)| state.advance(band, y)).collect()
}
```

For live ACI, call `predict` before the outcome arrives, then `observe` with the score and miss flag. For point forecasts set both band endpoints equal. For fixed calibration, compute `quantile` once and reuse `Band::calibrated` across test points.

## Methods and guarantees

Let α be the target miscoverage, n the calibration count and k = ⌈(n + 1)(1 − α)⌉. Ranks start at one. Rank n + 1 returns +∞. No interpolation is used.

| API | Construction |
|---|---|
| `split`, `cqr` | Expand the test band by the kth smallest max(Lᵢ − yᵢ, yᵢ − Uᵢ). Equal endpoints give absolute residuals. Negative [CQR](https://arxiv.org/abs/1905.03222) corrections can shrink a band. |
| `Plus::jackknife`, `Plus::cv` | For held-out residual magnitude rᵢ and matching test forecast pᵢ, take rank n + 1 − k of pᵢ − rᵢ and rank k of pᵢ + rᵢ. CV+ reuses the model indexed by each row's zero-based fold. |
| `Plus::minmax` | Expand the range of leave-one-out predictions by the kth residual magnitude. |
| `Weighted` | Sort scores and take the first prefix carrying at least 1 − α of total likelihood-ratio mass, including the test weight at +∞. [Covariate shift](https://arxiv.org/abs/1904.06019) requires a stable conditional outcome law and valid ratios. |
| `Aci` | [Adaptive conformal inference](https://arxiv.org/abs/2106.00170) uses αₜ₊₁ = αₜ + γ(α − missₜ) with a rolling corrected quantile. Levels ≤ 0 give the full line and levels ≥ 1 give the empty set. |
| `Enbpi` | [Xu and Xie, Algorithm 1](https://proceedings.mlr.press/v139/xu21h/xu21h.pdf) with means over models excluding each row. Take empirical rank ⌈n(1 − α)⌉ separately for the center across those test forecasts and the radius across FIFO absolute errors. Insert errors against stored centers in chronological order. |

Split and CQR give marginal coverage of at least 1 − α under exchangeability with a separately trained model. [Jackknife+](https://arxiv.org/abs/1905.02928) has a general 1 − 2α lower bound under exchangeability and symmetric fitting. Minmax gives at least 1 − α. CV+ has an additional finite-sample correction and its standard bound assumes equal folds. ACI controls long-run error frequency with immediate feedback. EnbPI coverage is approximate and depends on temporal dependence and forecast accuracy. Neither supplies unconditional per-date coverage under arbitrary drift.

## Counterfactuals and individual effects

Fit `Counterfactual` separately on each calibration arm. For arm probability p, set r = (1 − p)/p. Use p = e(x) for treated rows and 1 − e(x) for controls. The [Lei and Candès](https://arxiv.org/abs/2006.06138) population weight is 1 + r. For the missing outcome of an opposite-arm unit use r.

Under the [marginal sensitivity model](https://arxiv.org/abs/2111.12161), Γ ≥ 1 replaces r by [r/Γ, Γr]. Add one to both endpoints for the population target. The robust CDF uses lower weights through the candidate score and upper weights above it, including the test atom. Γ = 1 recovers ordinary weighting.

- `population_ite` accepts control then treated models, allocates α/2 per arm and returns [L₁ − U₀, U₁ − L₀].
- `observed_ite` uses the factual outcome directly and spends α on the missing arm.

These are marginal prediction sets for individual differences. They require consistency, overlap and valid weight bounds. Estimated propensities alone cannot certify coverage. The library does not estimate propensities, select Γ or fit the quantile and bootstrap learners.

## Same-host benchmark

[Recorded run](benchmarks/results.json), Apple M5 Max, 18 logical CPUs, 36 GiB RAM. The table reports medians of nine in-process measurements after two warmups. Ratios divide each row's time by Rust time at the indicated worker count. Compare matching worker counts for native speedups.

| Engine | Workers | Median ms | Time / Rust (1) | Time / Rust (4) | Max absolute error |
|---|---:|---:|---:|---:|---:|
| Rust | 1 | 10.750 | 1.00× | 3.40× | 0 |
| Clang | 1 | 20.125 | 1.87× | 6.36× | 0 |
| Rust | 4 | 3.165 | 0.29× | 1.00× | 0 |
| Clang | 4 | 5.761 | 0.54× | 1.82× | 0 |
| Python + bisect | 1 | 100.138 | 9.32× | 31.64× | 0 |
| Python + NumPy | 1 | 947.899 | 88.18× | 299.51× | 0 |

All six configurations produced identical binary64 endpoint hashes. The maximum absolute error covers every endpoint against the NumPy sliding-window reference. The timing includes rolling state construction, worker creation and output writes. It excludes file parsing, process startup, serialization, hashing and model fitting.

Rust and C process the same contiguous industry-major arrays with independent rolling windows, using scoped threads and pthreads respectively. Rust interleaves two binary searches. C narrows the second search using the deletion position. Python uses either an incrementally sorted list or NumPy sorted sliding windows. These are ACI kernel comparisons. No MAPIE, crepes, puncc, Stata or end-to-end learner speedup was measured. Rscript was absent from PATH. The optional R reference runs when available.

## Local verification

Run `./scripts/verify.sh` with Cargo, rustfmt, Clippy, Clang, Bash and uv. The script uses the staged scientific environment when available and otherwise resolves pinned Python dependencies with uv. It runs formatting, lint, release build and tests, CLI checks, [SIPP replication](benchmarks/empirical.py) and all available timing engines. It checks both README tables against the recorded results. Use `./scripts/verify.sh --record` to replace the measurement record and print updated tables. No hosted CI is required.

The [GDP fixture](benchmarks/realgdp.txt) comes from the [statsmodels v0.14.4 macrodata realgdp column](https://github.com/statsmodels/statsmodels/blob/v0.14.4/statsmodels/datasets/macrodata/macrodata.csv). Its sign partition checks causal arithmetic only. The SIPP checks compare coefficients and HC, HAC and CRV1 standard errors with statsmodels, CRV2/CRV3 with explicit cluster eigendecompositions, and analytical leave-one-out intervals with explicit refits. The bootstrap check verifies positive standard errors on the sample. It does not establish cross-engine bootstrap parity.
