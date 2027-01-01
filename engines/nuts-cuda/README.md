# nuts-cuda

Fit hierarchical Bayesian regressions from a formula and a data file without compiling a C++ model. Rust runs dynamic NUTS and ChEES-HMC on CPUs. On macOS, an optional Metal worker runs batched HMC trajectories for a Gaussian random-intercept and random-slope model. There is no NVIDIA CUDA backend.

## Fit a model

```sh
cargo build --locked --release
target/release/nuts --input benchmarks/ff49.json
target/release/nuts --input benchmarks/ff49.json --sampler chees
target/release/nuts --input benchmarks/ff49.json --mode grad-check

# Optional on a Metal-capable Mac with Swift
swiftc -O scripts/metal.swift -o target/release/nuts-metal
target/release/nuts --input benchmarks/ff49.json --sampler metal
```

The [complete specification](benchmarks/ff49.json) uses this model and data source.

```json
{
  "formula": "ret ~ 1 + lag + (1 + lag | industry)",
  "likelihood": "gaussian",
  "parameterization": "non_centered",
  "data": {"csv": "../data/ff49.csv.gz"},
  "compute_loo": false
}
```

CSV paths resolve relative to the specification. The reader accepts plain CSV, gzip CSV or inline JSON columns under `data.numeric` and `data.categorical`. It drops a row if a model column is empty, JSON null, `.`, `NA`, `N/A`, `NaN` or `null`. Unused columns do not affect selection. Output includes retained `observations` and `dropped`. Invalid numeric cells fail with a column and record number. Scaled, pivoted QR rejects dependent fixed effects and identifies the affected terms.

Use `--metric dense` for dense NUTS adaptation or `--threads 1` for sequential chains. Pathfinder initialization runs separate paths. The CLI reports population coefficients, group scales and correlations, residual parameters and diagnostics. Rust callers can access individual latent draws via `SamplerResult::unconstrained_draws`.

## Daily industry returns

The [Kenneth French 49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html) panel covers 6,747 response dates from 2000-01-04 through 2026-10-30. Each predictor is the same industry's prior trading-day return. Of 330,603 industry-days, 172,973 had positive returns, 156,393 negative and 1,237 zero. The arithmetic mean across all cells was 0.047001%. See the [data manifest](data/MANIFEST.md) for extraction, units and hashes.

A one percentage point increase in the previous return was associated with a **0.027957 percentage point decrease** in the fitted population mean return. The Gaussian model allows intercepts and slopes to vary by industry. It assumes independent residuals with a common scale. The interval below is conditional on those assumptions. Shared market shocks, serial dependence and changing volatility limit its interpretation.

| NUTS parameter | Mean | Posterior SD | 5th percentile | 95th percentile |
|---|---:|---:|---:|---:|
| `b_Intercept` | 0.048248 | 0.003012 | 0.043298 | 0.053186 |
| `b_lag` | -0.027957 | 0.004145 | -0.034825 | -0.021210 |
| `tau_industry[b:Intercept]` | 0.003089 | 0.002334 | 0.000257 | 0.007577 |
| `tau_industry[b:lag]` | 0.025386 | 0.003293 | 0.020407 | 0.031153 |
| `cor_industry[b:Intercept__lag]` | 0.123964 | 0.478600 | -0.710926 | 0.844488 |
| `sigma` | 1.689965 | 0.002055 | 1.686593 | 1.693325 |

Intercepts and residual scales are in percentage points. Slopes and correlations are dimensionless. Fixed coefficients have independent normal priors with SD 5. Group and residual scales have half-normal priors with scale 2.5. The correlation prior is LKJ with shape 1.5.

### Pooled regression sensitivity

The pooled OLS lag slope was **-0.022366**. The following standard errors apply to that pooled coefficient. They illustrate the effect of allowing observations on a trading day to move together.

| Variance estimate | Lag slope SE |
|---|---:|
| HC0 | 0.003376 |
| HC1 | 0.003376 |
| HC2 | 0.003376 |
| HC3 | 0.003377 |
| CRV1 | 0.005118 |
| CRV2 | 0.005179 |
| CRV3 | 0.005243 |
| HAC | 0.015048 |
| Industry bootstrap | 0.005150 |

`nuts_core::panel::panel_standard_errors` expects balanced, group-major data with aligned dates. CRV1 uses the group and residual degrees-of-freedom corrections. CRV2 uses the inverse square root of the within-cluster residual projection under an identity working covariance. CRV3 uses leave-one-industry-out shifts from the full estimate with multiplier (G − 1)/G. HAC uses date-summed scores and five Bartlett lags. The bootstrap uses 999 whole-industry resamples with seed 2026. Independent NumPy matrix calculations use the same resamples.

## Same-host measurements

[Raw runs, versions, checksums and diagnostics](benchmarks/results.json) were recorded on 2026-12-31 on an Apple M5 Max with 36 GiB RAM. Rust 1.98.1 used the release profile and `-C target-cpu=native`. Apple Clang 21.0.0 used `-O3 -mcpu=native -ffp-contract=off`. Python 3.12.14 used NumPy 2.6.0. Rscript was absent from PATH. The R implementation runs automatically when available. Stan and SAS were not timed.

### Deterministic likelihood kernel

Each engine consumes the same in-memory columns and pooled OLS probe. It returns a Gaussian log likelihood and derivatives with respect to intercept, slope and log residual scale for each industry. Preparation reads all 330,603 pairs and computes centered group summaries. Cached evaluation reuses those 49 summaries. Both paths exclude parsing, process startup, sampling, priors and parameter transformations.

| Work per call | Engine | Median ms | Engine time / Rust time | Max absolute difference vs Rust | Max absolute difference vs direct rows |
|---|---|---:|---:|---:|---:|
| Prepare + score | Rust | 0.162304687 | 1.00× | 0 | 7.27596e-12 |
| Prepare + score | Clang | 0.200968752 | 1.24× | 0 | 7.27596e-12 |
| Prepare + score | NumPy | 0.620950500 | 3.83× | 3.63798e-11 | 3.63798e-11 |
| Cached score | Rust | 0.000054405 | 1.00× | 0 | 7.27596e-12 |
| Cached score | Clang | 0.000060059 | 1.10× | 0 | 7.27596e-12 |
| Cached score | NumPy | 0.003884430 | 71.40× | 3.63798e-11 | 3.63798e-11 |

Each median uses nine timed batches after one warmup batch. The full pass averages 32 calls per batch and cached scoring averages 16,384. NumPy includes array dispatch. Every engine returned checksum `-13116.095501986789` (accurate sum of the 196 components divided by 49). Verification compares every component with Rust and with direct NumPy residual sums at absolute tolerance `1e-10`. The largest scaled finite-difference error in the separate full posterior gradient check was `3.84e-7` or less.

### Sampling the full panel

Four chains each ran 750 warmup iterations and retained 6,000 draws with seed 2026. The model has 104 unconstrained parameters. Timings are medians of seven repetitions of the same seeded fit. They include initialization, warmup, sampling and diagnostics after data and model preparation. Metal includes launching the worker and transferring batches. Diagnostic extrema cover the six reported parameters and four chain energies.

| Sampler | Median ms | Max split R-hat | Min bulk ESS | Min tail ESS | Min E-BFMI | Divergences |
|---|---:|---:|---:|---:|---:|---:|
| CPU NUTS | 3368.87 | 1.00369 | 645.7 | 2127.4 | 0.778 | 0 |
| CPU ChEES-HMC | 5219.97 | 1.00229 | 2999.1 | 5782.5 | 0.802 | 0 |
| Metal HMC | 5237.81 | 1.00311 | 880.0 | 2654.8 | 0.810 | 0 |

CPU NUTS was fastest here. ChEES-HMC had the highest minimum bulk ESS. The deterministic kernel speedups do not measure whole-sampler speedups. Monte Carlo agreement is checked using mean MCSE, separately from deterministic parity.

## Scope and limits

- Formulas support numeric interactions, correlated or independent group effects, nesting and centered or non-centered coefficients. `auto` currently chooses non-centering. The parser supports a subset of R formulas.
- The [model](crates/nuts-core/src/model.rs) implements Gaussian, Student-t, Bernoulli logit/probit, binomial, Poisson, negative binomial, cumulative ordinal, zero-inflated and hurdle counts, exponential and Weibull survival, and Cox partial likelihood. Auxiliary predictors are `sigma`, `zi` and `hu` for compatible families. The group cache applies to constant-scale Gaussian lines with at most one matching random block.
- CPU sampling uses reverse-mode autodiff with fused likelihood derivatives, multi-path Pathfinder, dual averaging and mass adaptation. The experimental Metal path accepts only a non-centered Gaussian line with one correlated group block, a diagonal metric and up to 253 groups. It uses CPU NUTS adaptation, randomized-length GPU leapfrogs in float32, and CPU float64 Metropolis energies. Each run checks the initial GPU gradients against CPU autodiff. GPU results carry single-precision integration error.
- PSIS-LOO computes independent pointwise contributions in blocks with relative efficiency fixed at one. Cox risk sets couple observations. Use `compute_loo: false` for Cox. The panel fit also disables pointwise LOO because leaving out individual rows does not evaluate future-date forecasts. Use chronological holdouts for that question.
- The previous synthetic fixtures remain available for development. All measurements above use the committed empirical panel.

## Reproduce locally

```sh
./scripts/verify.sh
# Record new timings with a Python environment containing NumPy
python3 benchmarks/run_benchmarks.py
```

The local gate checks repository hygiene, formatting, Clippy, release tests, Ruff, live numerical comparisons and the published tables. Set `PYTHON` to select the scientific interpreter. The benchmark runner overwrites the results file unless passed `--check`. Regenerate the corresponding table rows with `table_rows` in [the runner](benchmarks/run_benchmarks.py) when changing the recorded measurements.

[MIT license](LICENSE) for the software. See the [manifest](data/MANIFEST.md) for data attribution.
