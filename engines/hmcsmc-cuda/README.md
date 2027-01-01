# hmcsmc-cuda

Bayesian regression and programmable inference in Rust. The general engine runs in double precision on CPUs. An optional Apple Metal backend runs parallel Gaussian transitions on the GPU. The repository name is historical. There is no NVIDIA CUDA backend.

## Fit a model

Build with a recent stable Rust toolchain. These examples use the [committed data](data/MANIFEST.md) and emit JSON.

```bash
cargo build --release --locked
bin=target/release/hmcsmc
sipp=(--data data/sipp1991_401k.csv --y net_tfa --x e401,age,inc,educ)
gauss=(--model gaussian --sigma 60000 "${sipp[@]}")

"$bin" --mode exact "${gauss[@]}" --loo
"$bin" --mode nuts "${gauss[@]}" --metric dense --warmstart --warmup 400 --samples 600 --loo
"$bin" --mode chees "${gauss[@]}" --metric dense --chains 1024 --warmup 150 --samples 100
"$bin" --mode smc "${gauss[@]}" --particles 16384 --mutation hmc
"$bin" --mode smc "${gauss[@]}" --particles 100000 --mutation rwmh --resampling stratified
"$bin" --mode advi "${gauss[@]}" --family fullrank --iters 2000
"$bin" --mode pathfinder "${gauss[@]}" --paths 8
"$bin" --mode ols "${sipp[@]}" --se hc3
"$bin" --mode nuts --model student --sigma 60000 "${sipp[@]}"
"$bin" --mode nuts --model logistic --data data/sipp1991_401k.csv --y e401 --x age,inc,educ
```

- Supply a CSV with headers or a JSON array of records via `--data`. Both support gzip. Empty cells, dots, NA, N/A, NaN, null and absent JSON fields trigger complete-case deletion on selected columns. Malformed numbers and infinities are errors. Sampling commands write design metadata to stderr. Logistic outputs use alpha and numbered betas in predictor order.
- The intercept is automatic. Predictors use population SD scaling. Constant predictors become zero. The design reports SVD rank. Proper priors retain unidentified directions, and OLS returns the minimum-norm solution. Individual coefficients in aliased columns require care.
- Gaussian and Student-t (four degrees of freedom) models use a fixed observation scale `--sigma` and independent zero-mean normal coefficient priors with that same SD. This includes the intercept. Reported parameters are in response units. Logistic regression requires binary outcomes and uses prior SDs of 5 for the intercept and 2.5 for slopes.
- OLS supports `hc0` through `hc3`, `crv1` through `crv3` with `--cluster FIELD`, Bartlett `hac:L` in input order, and seeded pairs `bootstrap:B` with fixed scaling. These frequentist standard errors are separate from Bayesian posterior SDs.
- For custom models use `--spec graph.json` or implement `ProbModel` in Rust. See [integration tests](crates/hmcsmc-core/tests/integration_tests.rs) for a graph, a closure and batched reverse-mode AD. Run `"$bin" --help` for presets.

## Empirical results

The [receipt](benchmarks/results.json) uses seed 42. Both examples are descriptive. The SIPP regression conditions on three covariates and does not establish a causal effect of eligibility. The pooled return model assumes independent errors with scale 0.015. Industry returns share shocks within dates, so its model SDs can understate uncertainty. The `market` predictor is the lagged cross-industry average.

<!-- results:start -->
### SIPP 1991 household net financial assets

All entries are dollars. Slopes correspond to a one-standard-deviation increase in a predictor.

| Term | Posterior mean | Posterior SD | OLS | HC3 SE |
|---|---:|---:|---:|---:|
| intercept | 18,049.71 | 602.54 | 18,051.53 | 579.60 |
| e401 | 2,202.67 | 632.36 | 2,202.19 | 821.41 |
| age | 10,337.97 | 615.37 | 10,338.69 | 621.83 |
| inc | 22,502.51 | 677.78 | 22,505.08 | 2,148.83 |
| educ | 1,183.16 | 657.07 | 1,182.51 | 873.43 |

Across 9,915 households, the fitted difference between eligible and ineligible households at the same age, income and education is $4,558.81 (posterior SD $1,308.77). The exact log Bayes factor for including eligibility is 1.5139.

### Posterior checks on SIPP

For each coefficient, divide the absolute error in its estimated mean by its exact posterior SD. The last column reports the largest of those ratios.

| Method | Eligibility slope ($ per SD) | Largest standardized error |
|---|---:|---:|
| Rust NUTS with Pathfinder initialization | 2,196.52 | 0.0122 |
| Rust ChEES | 2,205.26 | 0.0041 |
| Rust SMC with HMC | 2,208.43 | 0.0153 |
| Full-rank ADVI | 2,189.88 | 0.0325 |
| Pathfinder | 2,195.30 | 0.0563 |
| Metal NUTS | 2,201.88 | 0.0060 |
| Metal ChEES | 2,199.82 | 0.0045 |
| Metal SMC with HMC | 2,190.69 | 0.0189 |
| Metal SMC with RWMH | 2,207.20 | 0.0200 |

Rust NUTS had 0 divergences and maximum split R̂ 1.0021. ChEES had 0 divergences and maximum split R̂ 1.0096. Rust SMC estimated log evidence at -122,792.0612 against the analytic -122,792.0316.

PSIS flagged 1 case with Pareto k above 0.7 (maximum 0.752). Use exact Gaussian leave-one-out ELPD -122,778.949 here. The PSIS estimate is -122,779.190.

### French industry returns

The pooled Gaussian fit uses 330,554 industry-days. Coefficients are basis points per predictor SD. The intercept is the fitted return at average predictor values. The OLS comparison clusters by trading date to allow arbitrary dependence among industries on the same day.

| Term | Posterior mean (bp) | Model SD (bp) | OLS (bp) | Date CRV1 SE (bp) |
|---|---:|---:|---:|---:|
| intercept | 4.740 | 0.261 | 4.740 | 1.486 |
| lag | 1.145 | 0.378 | 1.145 | 1.024 |
| lag2 | -1.328 | 0.262 | -1.328 | 2.870 |
| magnitude | 1.409 | 0.262 | 1.409 | 2.477 |
| market | -6.906 | 0.378 | -6.906 | 2.849 |

### Same-host Student-t leapfrog timings

Speedup equals the row median divided by the corresponding Rust median. Errors compare with Rust on ten threads. The checksum is the mean of all final coordinates and momenta.

| Sample | Engine | Median ms | Rust 1T speedup | Rust 10T speedup | Checksum | Absolute checksum Δ | Max absolute Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| SIPP | Rust 1T | 75.5578 | 1.00× | 5.02× | 5.414929121187012 | 0 | 0 |
| SIPP | Clang 1T | 93.2940 | 1.23× | 6.20× | 5.414929121187012 | 0 | 1.07e-14 |
| SIPP | Rust 10T | 15.0365 | 0.20× | 1.00× | 5.414929121187012 | 0 | 0 |
| SIPP | Clang 10T | 15.4620 | 0.20× | 1.03× | 5.414929121187012 | 0 | 1.07e-14 |
| SIPP | NumPy | 128.9365 | 1.71× | 8.57× | 5.414929121187012 | 0 | 3.91e-14 |
| SIPP | R | 329.9561 | 4.37× | 21.94× | 5.414929121187013 | 8.88e-16 | 1.07e-14 |
| FF49 | Rust 1T | 62.0213 | 1.00× | 4.88× | 0.8620835311115862 | 0 | 0 |
| FF49 | Clang 1T | 74.3200 | 1.20× | 5.85× | 0.8620835311115862 | 0 | 1.42e-14 |
| FF49 | Rust 10T | 12.7120 | 0.20× | 1.00× | 0.8620835311115862 | 0 | 0 |
| FF49 | Clang 10T | 13.1520 | 0.21× | 1.03× | 0.8620835311115862 | 0 | 1.42e-14 |
| FF49 | NumPy | 152.3224 | 2.46× | 11.98× | 0.8620835311115886 | 2.44e-15 | 3.69e-13 |
| FF49 | R | 260.5951 | 4.20× | 20.50× | 0.8620835311115858 | 4.44e-16 | 5.68e-14 |
<!-- results:end -->

## What the benchmark measures

The recorded machine was an Apple M4 with 10 CPU cores and 16 GiB RAM. The Rust example prepared standardized double-precision columns, initial states and step size once per configuration. The other engines read the same binary inputs before timing. Rust and C include worker startup and join in the parallel times. Each process discarded one warm-up and timed nine integrations internally. Rust used release optimization, fat LTO, one codegen unit and native CPU code generation. C used `clang -O3 -mcpu=native -pthread`. NumPy used Accelerate and R used OpenBLAS with their host defaults.

The timed operation is a batch of unit-mass Student-t leapfrog trajectories. SIPP uses 1,024 chains and eight steps. The daily panel uses 32 chains and six steps. Each step updates all positions and momenta, with one additional force evaluation at the starting point. The force reads all observations. No sampling decisions, parsing, diagnostics or process launch enter these kernel times. The harness compares every final coordinate and momentum with a tolerance of 1e-10. The JSON retains raw times, state hashes, data hashes, software versions and numerical errors.

The saved ten-thread Rust medians were about 3% faster than Clang. A subsequent local verification run put Clang slightly ahead on both workloads. Rust cleared 10× over NumPy on the larger panel and fell short on SIPP. Differences of a few percent can change with host load. These measurements cover the four-predictor integration kernel. They do not measure end-to-end speed against Stan, PyMC or BlackJAX. The analytic and Monte Carlo checks use separate Gaussian fits.

## Inference and diagnostics

- CPU multinomial NUTS uses generalized U-turn checks, dual averaging and windowed diagonal or dense adaptation. ChEES-HMC uses an ensemble metric, Halton jitter, harmonic-mean acceptance and Adam trajectory updates. `--warmstart` initializes either from PSIS-resampled L-BFGS paths. ADVI supports mean-field or full-rank families with Adam or RMSProp.
- Tempered SMC starts from the prior, selects temperatures by ESS bisection and mutates with covariance-preconditioned HMC or block random-walk Metropolis. The CLI reports ESS, temperature, acceptance and the evidence increment at each stage. SMC log evidence and differences of two estimates have Monte Carlo error. Gaussian `exact` uses augmented QR for analytic evidence. Subtract log evidence only for fits on identical observations with the same response units.
- CPU MCMC summaries include rank-normalized folded split R̂, bulk and tail ESS and Monte Carlo SE. The library also exposes energy diagnostics and pointwise PSIS-LOO. `--loo` reports the largest Pareto k and the number above 0.7. Gaussian `exact --loo` holds design scaling fixed across deletions. Check convergence, predictive sensitivity and prior dependence before interpreting estimates.

## Apple GPU

```bash
swiftc -O -emit-library metal/bridge.swift -o target/libhmc.dylib
"$bin" --mode compact "${gauss[@]}" | python3 metal/sample.py --mode nuts --count 1024
"$bin" --mode compact "${gauss[@]}" | python3 metal/sample.py --mode chees --count 1024
"$bin" --mode compact "${gauss[@]}" | python3 metal/sample.py --mode smc --count 16384
```

The optional Swift bridge loads Metal kernels for a fixed Gaussian computation graph with up to eight coefficients. Metal evaluates the reverse pass, leapfrogs, slice NUTS trees (depth limit six), and HMC or random-walk acceptance in float32. NumPy supplies random inputs, adapts diagonal or dense metrics, controls ChEES and performs SMC weighting and systematic resampling. GPU summaries use moment checks against the analytic posterior. The CPU parity tolerance applies only to the deterministic double-precision benchmark. Use the Rust engine for general model graphs, VI and full diagnostics.

## Reproduce locally

Use Python 3.12 with NumPy, SciPy, pandas and statsmodels, Ruff, Clang and Rust with Clippy and rustfmt. R runs when `Rscript` is available. On Apple Silicon, the GPU checks run when `swiftc` is available. The recorded versions are in the receipt.

```bash
export PYTHON=/tmp/sota-venv/bin/python  # or your scientific Python executable
./scripts/verify.sh
"$PYTHON" benchmarks/run_benchmarks.py --panel target/panel.csv
"$bin" --mode ols --data target/panel.csv --y ret --x lag,lag2,magnitude,market --se crv1 --cluster date

# Refresh measured results and regenerate these tables
"$PYTHON" benchmarks/run_benchmarks.py
"$PYTHON" benchmarks/tables.py
```

Verification runs locally and preserves the saved timings. See the [codebase ledger](docs/CODEBASE_LEDGER.md) for implementation details and limits.
