# grf-rs

Honest generalized random forests for Rust, R and Python. Estimate conditional effects, project doubly robust scores onto covariates, evaluate treatment rankings or optimize a shallow policy tree. The native CLI also runs a cross-fitted binary treatment analysis directly from a table.

## 401(k) eligibility and household financial assets

```sh
cargo build --release --locked
target/release/grf analyze data/sipp1991_401k.csv net_tfa e401 \
  age,inc,fsize,educ,db,marr,twoearn,pira,hown 256 > target/analysis.json
```

In the [1991 SIPP extract](data/MANIFEST.md), 3,682 of 9,915 observations were eligible. Average net financial assets were $30,347.39 for eligible households and $10,788.04 for others. The raw gap of $19,559.34 fell to **$8,549.65** after adjustment. Eligibility is the treatment here. Participation (`p401`) is excluded from the controls.

| Cross-fitted statistic | Estimate | SE |
|---|---:|---:|
| AIPW average contrast, dollars | 8,549.65 | 1,170.24 |
| BLP age slope, dollars per year | 204.86 | 109.81 |
| Mean calibration coefficient | 1.1721 | 0.1730 |
| Differential calibration coefficient | 0.3770 | 0.5632 |
| AUTOC, dollars | 2,146.74 | 2,879.27 |
| Qini, dollars | 1,164.72 | 464.14 |

The differential calibration test gives a one-sided p-value of 0.252 against zero. Evidence for heterogeneous effects depends on the statistic. Qini puts less weight on extreme top ranks than AUTOC. These are exploratory, unweighted estimates. A causal interpretation requires conditional exchangeability, overlap and appropriate pre-treatment controls. The analysis makes no survey-design correction.

The command accepts `grf analyze FILE Y W X1,X2,... [TREES [CLUSTER]]`. Use a headered CSV or a JSON array of row objects, optionally gzip compressed. Selected fields must be numeric. Empty fields, missing JSON keys, null, NaN strings, NA, N/A and a single dot cause complete-case deletion. Other malformed values fail. JSON output records the number dropped, estimates, diagnostics and predictions in retained row order. Use nonnegative integer cluster IDs.

Two random folds hold out whole clusters or individual rows. Each fold fits separate outcome and propensity forests, uses their cluster-OOB predictions to train the causal forest, then predicts all three quantities on the held-out fold. The defaults are seed 2026, 256 trees per fit and a 20-row structure minimum. Propensities are clipped to [0.02, 0.98]. No held-out SIPP predictions required clipping. The minimum overlap was 0.0733 and the maximum observed inverse weight was 11.92. The outcome regressions are m − eτ and m + (1 − e)τ. ATE, projection and calibration use HC3 or CRV1 with clusters. RATE uses rank influence functions.

## Measured performance

The [receipt](benchmarks/results.json) records every sample, data and output hashes, checksums, versions and the empirical results. Apple M4, macOS arm64, Rust 1.101.0 with native CPU targeting, Apple Clang 21 with `-O3 -mcpu=native -ffp-contract=off`, Python 3.12.13 with NumPy 2.6.0, R 4.6.2. Each median covers nine in-process calls after three warmups. Startup and file I/O are excluded. Ratios are elapsed time divided by Rust time.

### Best split on presorted gradients

| Workload | Engine | Median ms | Time / Rust | Max absolute error | Sum error |
|---|---|---:|---:|---:|---:|
| SIPP | Rust | 0.046083 | 1.00× | 0 | 0 |
| SIPP | Clang C | 0.083000 | 1.80× | 0 | 0 |
| SIPP | NumPy | 2.246542 | 48.75× | 0 | 0 |
| SIPP | R | 1.216000 | 26.39× | 0 | 0 |
| FF49 | Rust | 0.278500 | 1.00× | 0 | 0 |
| FF49 | Clang C | 0.875000 | 3.14× | 0 | 0 |
| FF49 | NumPy | 7.491208 | 26.90× | 0 | 0 |
| FF49 | R | 6.430000 | 23.09× | 0 | 0 |

The single-threaded kernel returns the best legal left-child size and gain for each sorted feature, with at least 10 rows per child. All engines used the same feature values, gradient labels and parent means. The Rust code is the scalar search called by the tree builder. It maintains four independent maxima and skips runs of tied keys. C uses a scalar prefix loop. NumPy and R vectorize over candidate cuts within each variable-length node. Sorting, gradient construction and nuisance estimation are excluded. All four output hashes agree within each workload.

* **SIPP** evaluates eight covariates within each age, 320 searches and 79,320 feature values. Robinson gradients use held-out residuals with assets in thousands of dollars.
* **FF49** uses all 49 daily industry series, 2000–2026. Within each industry-year, the response is the industry return and the regressor is the equal-weight average of the 49 returns, both demeaned. Split on the absolute previous-day industry return. One date is lost to lagging, leaving 330,603 industry-days and 1,323 searches. This tests conditional slope heterogeneity without a causal interpretation.

### Fit and predict on SIPP

| Engine | Median ms | Time / Rust | Mean prediction, dollars |
|---|---:|---:|---:|
| Rust | 40.622042 | 1.00× | 9,060.73 |
| CRAN grf 2.6.1 | 67.081000 | 1.65× | 9,055.36 |

Both libraries fit 128 honest trees on 9,915 rows with the same supplied nuisance predictions, seed 2026, four threads, mtry 3 and a node-size setting of 20. Timing includes fitting and predicting on all training features through the language bindings. CRAN uses `ci.group.size=1` with OOB prediction disabled. Random sampling, node-size semantics and splitting rules differ. Prediction correlation was 0.894 and RMSE between engines was $3,317.30. The exact parity gate applies only to the common deterministic kernel. The full forest speedup was 1.65×. The mean prediction here is distinct from the cross-fitted AIPW estimate above.

## Local verification

Use stable Rust with rustfmt and Clippy, Clang, R with headers and CRAN `grf`, and Python with NumPy, pandas, SciPy and statsmodels. Install `grf` locally if needed.

```sh
mkdir -p target/rlib
Rscript -e 'install.packages("grf", lib="target/rlib", repos="https://cloud.r-project.org")'
./scripts/verify.sh
```

The script uses `/tmp/sota-venv/bin/python` or falls back to `python3`. Set `PYTHON` to an interpreter path to override it. Fresh measurements go to `target/results.json`. To refresh the tracked receipt, use `RESULTS=benchmarks/results.json ./scripts/verify.sh`. The verifier checks hashes, inference against SciPy and statsmodels, R/Python/CLI parity, and the multi-engine split search. It rejects hosted workflows and tracked runner artifacts.

### Rust

```rust
use grf_core::{Matrix, Result, forest::Config, model::{Method, Model, Prediction}};

fn estimate(features: &[f64], yw: &[f64], n: usize, query: &[f64], m: usize)
    -> Result<Vec<Prediction>>
{
    let fit = Model::fit(Matrix::new(features, n)?, Matrix::new(yw, n)?,
                         Method::Causal, None, Config::default())?;
    fit.predict(Matrix::new(query, m)?, true)
}
```

Here `yw` contains all outcomes followed by all binary treatments. Pass cluster IDs in place of `None` to keep sampling and inference at the cluster level. Call `fit.oob(training_features)` in original row order for out-of-bag estimates. Use `policy::dr_rewards` followed by `policy::optimize` to retain the decision tree, total reward and action predictor.

### Python, R and CLI

After verification creates the trial files, these calls estimate the effect of delivery method at each vitamin C dose in [R's ToothGrowth experiment](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/ToothGrowth.html). All three use the same seed, training data and query.

```python
import numpy as np
from bindings.grf import run

train = np.memmap("target/trial.bin", dtype="float64", mode="r", shape=(60, 3), order="F")
query = np.unique(train[:, 0])[:, None]
print(run(1, train, 1, query, trees=128, se=True))
```

```r
source("bindings/grf.R")
train <- with(ToothGrowth, cbind(dose, len, as.double(supp == "OJ")))
grf(1, train, 1, matrix(unique(train[,1])), trees = 128, se = TRUE)
```

```sh
# OP N P ARG TREES SEED CLUSTERED SE MIN_LEAF OUTPUT_COUNT TRAIN [QUERY]
target/release/grf 1 60 1 0 128 1 0 1 5 6 target/trial.bin target/query.bin
```

The positional CLI maps immutable native-endian binary doubles and prints one number per line in column order. Python requires aligned Fortran-contiguous float64 matrices. R uses double matrices through `.Call`. The boundary borrows inputs without copying. Residuals, model state, scratch space and outputs require memory. Avoid concurrent writes to borrowed buffers. These interfaces fit and predict in one call. Reuse the Rust model for repeated prediction.

### Column contract

Training starts with `p` feature columns, then the columns below. With `clustered=1`, append a nonnegative integer cluster ID. Queries contain only features. Omitting a query evaluates training rows using all trees. With `se=1`, append one standard error column per estimate for methods 0, 1, 2, 4 and 5.

| Op | Method | Columns after features | Result |
|---:|---|---|---|
| 0 | Regression | Y | Conditional mean |
| 1 | Causal | Y, W or Y, W, m, e | CATE |
| 2 | Instrumental | Y, W, Z or Y, W, m, e, Z, r | Local IV ratio |
| 3 | Quantile | Y | Conditional quantile at `arg` in (0,1) |
| 4 | Multi-arm | Y, arm or Y, arm, m, e₁, …, eₖ | K contrasts with arm 0 |
| 5 | Survival | U, W, m, e, Δ, G, Q, H | Restricted mean survival contrast |
| 6 | Policy | One DR reward per action | Zero-based action at maximum depth `arg` |
| 7 | BLP | DR score | p coefficients then p robust SEs |
| 8 | RATE | DR score | AUTOC, SE, Qini, SE |
| 9 | Binary DR | W, e, μ₀, μ₁ | Augmented treatment score |
| 10 | Action DR | arm, all μ, all propensities | One reward per action |
| 11 | AIPW average effect | W, e, μ₀, μ₁ | Estimate, SE, minimum overlap, maximum observed inverse weight |
| 12 | Calibration | W − e, τ | Two rows with coefficient, SE and upper-tail p-value |

For 11 the feature is Y. For 12 it is Y − m. For operations 7, 11 and 12, `arg=0` chooses HC1 or CRV1 automatically. Values 1–4 select HC0–HC3, 5–7 select CRV1–CRV3, 8 selects Bartlett HAC with `min_leaf` lags, and 9 selects a fixed-design Rademacher wild bootstrap with `trees` draws and the given seed. The bootstrap draws one sign per independent row or cluster. CRV2 and CRV3 adjust the residual vector of each cluster by the inverse square root or inverse of its residual-maker block. Singular adjustments return errors.

For BLP include an intercept explicitly. For RATE the sole feature is the priority, higher first. For 9 and 10 the sole feature is Y. Arms start at zero. Binary matrix inputs must be finite. Use held-out or cross-fitted nuisances and independent evaluation rankings.

## Estimating equations

Each tree samples floor(G/2) of G clusters without replacement. The first floor(G/4) determine splits. The rest supply estimation outcomes. A split lacking honest support in either child collapses. Each tree places equal mass on observations in the query leaf. The average of these distributions gives weights α.

* **Forests.** Write y = Y − m(X), w = W − e(X) and z = Z − r(X) for residuals from conditional means. Causal forests set z = w. The [local moment](https://arxiv.org/abs/1610.01271) solves Σ αᵢ zᵢ(yᵢ − wᵢᵀθ) = 0. CART maximizes squared child mean separation of inverse-Jacobian-scaled scores times nL nR / n. Multi-arm scores use residualized nonbaseline indicators. Short causal and IV layouts fit cluster-out-of-bag regression forests and clip estimated binary treatment probabilities to [10⁻⁶, 1 − 10⁻⁶].
* **Quantiles.** Split on q − 1{Y ≤ node quantile}. Return the smallest outcome whose weighted empirical CDF reaches q.
* **Survival.** For horizon h, U = min(T,C,h), Δ = 1{min(T,h) ≤ C}. Supply conditional censoring survival G(U), conditional expected restricted lifetime Q(U) given survival beyond U, and H = ∫₀ᵁ Q(t) dΛc(t) / G(t), conditional on treatment and features. Use the [augmented outcome](https://arxiv.org/abs/2001.09887) [ΔU + (1 − Δ)Q]/G − H and m = E[min(T,h) given X]. G must be positive. The caller estimates the survival nuisances.
* **Inference.** For each tree linearize its leaf moment at the forest estimate using the forest Jacobian. The [IJ variance](https://arxiv.org/abs/1510.04342) sums squared covariances of this influence with cluster inclusion indicators, scaled by G(G − 1)/(G − s)² for s sampled clusters. This is the raw IJ. Finite tree counts can inflate it. Nuisance fits are held fixed.
* **Evaluation.** The reward for action a is μₐ + 1{W = a}(Y − μₐ)/eₐ. Binary scores subtract the control reward. BLP uses column-pivoted QR and a second QR on the retained factor for a minimum-norm solution. Inspect rank before interpreting individual coefficients. The Rust projection also reports maximum leverage and the Frobenius condition number of the retained triangular factor. [Calibration](https://grf-labs.github.io/grf/reference/test_calibration.html) regresses residual outcomes on residual treatments multiplied by mean and centered CATE, without an intercept. RATE integrates the top-u score mean minus the overall mean against 1 (AUTOC) or u (Qini). Tied priorities enter fractionally. Influence SEs account for estimating ranks.
* **Policy.** Maximize summed DR rewards over all distinct observed axis-aligned cuts up to depth d. Subtract rewards from the row maximum to obtain nonnegative regret. Prune a branch when a child exhausts the incumbent budget. Paired action lanes permit vectorization. Exact search remains combinatorial in depth and distinct cuts.

Identification requires overlap and appropriate causal assumptions. A CLATE interpretation also needs instrument validity, relevance and monotonicity. Use `Model::weights` for observation weights and `Model::first_stage` for the local residual first-stage slope, partial R² and effective row count. These diagnostics give no weak-IV coverage guarantee. Short multi-arm input requires contiguous integer arms 0 through K and fits OOB outcome and arm indicator forests, flooring probabilities at 10⁻⁶ before normalization. Survival analysis assumes conditionally independent censoring. Quantile SEs are unavailable. Treatment effect estimates need independent validation before use in decisions.
