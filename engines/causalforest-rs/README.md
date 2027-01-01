# causalforest-rs

Rust library and CLI for heterogeneous treatment effects, honest causal and instrumental forests, and optimal treatment assignment. Both crates use the standard library and forbid unsafe code. The [data manifest](data/MANIFEST.md) records the two empirical inputs and how to reproduce the flight extract.

## Run the household analysis

```sh
cargo build --release
bin=./target/release/causalforest
file=data/sipp1991_401k.csv
x=age,inc,educ,fsize,marr,twoearn,db,pira,hown

"$bin" cate --input "$file" --y net_tfa --w e401 --x "$x" \
  --method dr --folds 5 --trees 50 --seed 42 --gates 4
"$bin" causal --input "$file" --y net_tfa --w e401 --x "$x" --trees 200
"$bin" instrumental --input "$file" --y net_tfa --w p401 --z e401 --x "$x" --trees 300
"$bin" blp --input "$file" --y p401 --x e401,educ,fsize --covariance hc3
```

Use `--summary` on `cate` for the estimate, score SE, retained count, propensity boundary count and fit time. The full output includes scores, individual predictions, GATES, CLAN, calibration and RATE. The `blp` command projects any supplied response on an intercept and the chosen columns. For a heterogeneity projection, supply DR scores as the response.

CSV requires a header and numeric fields. Empty cells, NA, NaN, null, Stata dots and extended missing codes are missing. The CLI omits incomplete training rows across selected columns together and reports the count on stderr. JSON uses a row matrix `x`, aligned arrays `y`, `w`, optional `clusters` and instrument `z`. Use JSON null for missing values. Prediction rows must be complete. Supply `x_test`, `ci_group_size` of 1 and the flag `--variance` for IJ prediction errors. The default group size of 2 uses half-sample BLB.

## Empirical results

Differences use unrounded means. The 1991 SIPP comparison uses 401(k) **eligibility** and net financial assets in dollars. The forest adjustment uses the nine covariates in the command above. Quartiles run from the lowest to highest predicted effect. These observational contrasts depend on overlap and control of confounding. The flight workload measures the association between scheduled departure time and late arrival, adjusting only for month.

| SIPP 401(k) eligibility | Households | Mean net financial assets |
|---|---:|---:|
| Ineligible | 6,233 | $10,788.04 |
| Eligible | 3,682 | $30,347.39 |

The raw difference was $19,559.34. The Rust DR learner estimated $7,909.71 after adjustment (score SE $1,136.15).

| Predicted effect quartile | Mean DR score |
|---|---:|
| 1 | $5,045.91 |
| 2 | $7,741.20 |
| 3 | $7,058.23 |
| 4 | $11,795.08 |

The top-minus-bottom contrast was $6,749.17 (p = 0.0968). The joint test of equal quartile means gave p = 0.4119. These results give little evidence for using the ranking to assign treatment.

### Five-fold binary AIPW

| Sample | Rows | Adjusted difference (pp) | IID score SE (pp) |
|---|---:|---:|---:|
| Positive net assets, eligible minus ineligible | 9,915 | 16.2467 | 1.0891 |
| Late arrival, PM minus AM | 327,346 | 15.1290 | 0.1428 |

### Matched kernel timings

| Sample | Engine | Compute (ms) | One-fit wall (ms) | Compute / Rust | Max absolute error |
|---|---|---:|---:|---:|---:|
| SIPP | Rust | 0.003160 | 6.860 | 1.000× | 5.551e-17 |
| SIPP | Clang | 0.003785 | 6.829 | 1.198× | 1.110e-16 |
| SIPP | R | 0.144000 | 187.618 | 45.573× | 1.388e-16 |
| SIPP | NumPy | 0.051145 | 64.733 | 16.186× | 1.110e-16 |
| SIPP | Stata Mata | 2.472000 | 893.978 | 782.335× | 5.551e-17 |
| Flights | Rust | 0.083640 | 11.744 | 1.000× | 1.665e-16 |
| Flights | Clang | 0.083619 | 17.336 | 1.000× | 1.665e-16 |
| Flights | R | 3.340000 | 185.675 | 39.933× | 5.551e-17 |
| Flights | NumPy | 1.084549 | 69.463 | 12.967× | 5.551e-17 |
| Flights | Stata Mata | 73.980000 | 1040.255 | 884.509× | 5.551e-17 |

### SIPP forest fits

| Engine | Estimate ($) | SE ($) | Compute (ms) | Wall (ms) | Compute / Rust | Difference from Rust ($) |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 7,909.71 | 1,136.15 | 198.024 | 208.823 | 1.00× | +0.00 |
| R grf | 7,615.19 | 1,156.03 | 897.000 | 1455.023 | 4.53× | -294.52 |
| Python scikit-learn | 7,869.10 | 1,148.85 | 1053.308 | 2093.588 | 5.32× | -40.61 |
| Stata cate aipw | 7,726.40 | 1,153.70 | 5936.000 | 6821.953 | 29.98× | -183.31 |

Rust took 0.024% longer than Clang on the large kernel in the longer batches. In the initial 50-fit batches the corresponding medians were 0.108323 ms for Rust and 0.070760 ms for Clang. The host was shared. Small timing differences are sensitive to batch length and load. The forest fits fell short of a 10× speedup over R and Python.

## What the timings measure

[Raw timings, versions, checksums and full result vectors](benchmarks/results.json) come from seven fresh processes per engine and workload on one Apple M4 with 10 logical CPUs and 16 GiB RAM. Each ratio divides the engine's median compute time by Rust's. A ratio above one favors Rust. Builds, dataset preparation and accuracy checks run outside the timers.

* **Matched kernels.** Five-fold AIPW with saturated stratum means and empirical propensities. Each engine reads the same encoded CSV. Folds cycle in retained file order. SIPP uses positive assets and income bands. Flights use a 15-minute arrival threshold and departure month. Each fit builds counts, trains on four folds at a time and aggregates held-out score moments. The maximum error covers the overall contrast, each group contrast and all corresponding score SEs against an independent rowwise NumPy calculation. Units are proportions for parity and percentage points (pp) for the empirical table.
* **Timing boundaries.** Compute is time inside the process after parsing, divided by the number of fits. The first batches ran 1,000 fits on SIPP and 50 on flights. Native timings varied substantially over these short intervals on the shared host. For both Rust and Clang the table uses 50,000 fits on SIPP and 2,000 on flights. The receipt retains the short native samples as well. One-fit wall time uses a separate fresh process, including startup, input and output. The raw batch walls are also retained. Stata uses `timer on 1` and `timer off 1`. Rust and Clang use single-thread fold histograms and interleave eight streams of five-row blocks to reduce consecutive writes to the same counter. The C build uses `clang -O3 -mcpu=native`. The 327,346-row workload measures the categorical learner only.
* **Forest fits.** Each process fits one model, with five folds, seed 42 and 50 trees per forest. Rust, R and Python fit regression forests for propensity and arm means, clip propensities at 0.02 and 0.98, then regress DR scores on features. R uses `grf::regression_forest`, Python uses scikit-learn, and StataNow SE runs native `cate aipw` with random forests for all three model options. Forests use each implementation's parallelism. Fold draws, split criteria, honesty, regularization and standard errors differ. Dollar gaps measure model disagreement. Only the matched kernels have an analytical parity target. Clang implements that kernel only.

## Estimators and limits

* `cate --method po` partials out outcome and treatment. It shares the local residual moment forest with `r`. The former plug-in PO implementation is available as `t`. `aipw` uses arm predictions for individual contrasts and augmented scores for the average. `dr` adds a second-stage regression forest. These are related to [Stata's estimators](https://www.stata.com/manuals/causalcate.pdf). They do not reproduce Stata's defaults or random streams. Continuous-treatment R uses a residual slope. The plug-in T score SE omits first-stage uncertainty.
* Cluster IDs keep units together across folds and in honest tree sampling. The heterogeneity statistics use a single split scheme with out-of-bag second-stage predictions. They do not implement repeated split aggregation or account for every ranking and model-selection step. The DR fit leaves local SEs unavailable for its OOB predictions. RATE uses a bootstrap. Flight score SEs assume independent records for the benchmark only.
* `blp --covariance` accepts `hc0` through `hc3`, `crv1` through `crv3` with `--clusters column`, `hac:4` for four Bartlett lags in row order, or `wild:999` for 999 Rademacher residual draws. The library exposes `weighted_ols` for positive weights. Pivoted QR fixes aliased coefficients to zero and returns null SEs in JSON. CRV2 uses an identity working model. CRV3 centers deleted fits on the full fit. These options apply to projections, not forest prediction variance.
* Causal forests support ATE, ATT, ATC and overlap targets. Instrumental forests use residual covariance ratios. A local causal interpretation requires instrument validity, relevance and appropriate compliance assumptions. There is no weak-instrument robust interval. Finite-tree IJ corrections can truncate to zero. BLB uses a heuristic positive fallback when within-group noise dominates. See the [ledger](docs/CODEBASE_LEDGER.md) for observed failures.
* `policy-tree` accepts JSON `x` and a per-action reward matrix `gamma` or binary `dr_scores`. CSV takes `--x` and `--dr_scores`. Branch and bound searches distinct feature cutoffs with `--split-step 1`. Larger steps approximate the optimum. Depth is capped at 64 for recursion safety. Runtime grows combinatorially, so use shallow trees and evaluate learned policies on independent records.
* Other library modules include multi-arm, survival, quantile, classification and local linear forests. The CLI also inspects numeric CSV, Arrow IPC and a subset of Parquet. The comparisons here cover the specified empirical tasks only.

## Local verification

```sh
./scripts/verify.sh
```

The full gate uses Cargo, Clang, uv, macOS system utilities, licensed StataNow 19.5 SE, R with grf and data.table, and Python with NumPy, SciPy, pandas, statsmodels and scikit-learn. Set `BENCH_PYTHON`, `RSCRIPT` and `STATA` to select binaries. The runner sets `R_LIBS_USER` to `target/rlib`. If grf and data.table are missing from the system library, run the following from the repository root.

```sh
mkdir -p target/rlib
R_LIBS_USER="$PWD/target/rlib" Rscript -e 'install.packages(c("grf", "data.table"), repos="https://cloud.r-project.org")'
```

For a Rust-only check run `cargo test --workspace --release`.

Verification checks source hygiene, formatting, Clippy, release tests, numerical reference calculations, saved medians and one live replay per engine. To collect a new seven-run receipt, run `python benchmarks/run_benchmarks.py` in the scientific environment. Use `--tables` to regenerate the Markdown tables. No hosted CI is configured.
