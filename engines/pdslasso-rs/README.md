# pdslasso-rs

Sparse high-dimensional regularized causal inference and cross-fitted Double/Debiased Machine Learning engine in pure `std` Rust (`#![forbid(unsafe_code)]`, zero external runtime dependencies).

Replaces Stata's `lassopack` (`lasso2`, `rlasso`, `pdslasso`, `ivlasso`), built-in `dsregress` / `poregress` / `xporegress` / `dslogit` / `dspoisson` / `poivregress` / `xpoivregress`, and `ddml` with a native SoA + lazy-Gram coordinate-descent engine.

## Implemented Estimators & Inference

1. **Penalized Regression & Screening (`lasso2`, `pdslasso_core::lasso`):**
   - Elastic Net ($\alpha \in [0, 1]$), Lasso ($\alpha = 1$), Ridge ($\alpha = 0$ via Cholesky & $p > n$ Woodbury dual), Adaptive Lasso ($|\hat{\beta}_j^{(0)}|^{-\gamma}$), and Belloni–Chernozhukov–Wang (2011) pivotal Square-Root Lasso.
   - Contiguous SoA column-major `PreparedX` layout, Friedman–Hastie–Tibshirani lazy-Gram covariance-update active-set coordinate descent ($O(s^2)$ inner sweeps in L1 cache independent of $n$), sequential strong + Gap-Safe screening, exact KKT certification, AIC/BIC/EBIC/AICc, $K$-fold CV (`lambda.min`, `lambda.1se`), and Post-Lasso OLS.

2. **Rigorous Plugin Lasso (`rlasso`, `pdslasso_core::rlasso`):**
   - Belloni–Chernozhukov–Hansen (2012, 2014) iterative plugin penalty with homoskedastic, heteroskedastic, and cluster-robust score loadings, X-independent asymptotic quantile $\Phi^{-1}(1 - \gamma / (2p))$, and X-dependent Chernozhukov–Chetverikov–Kato (CCK) Gaussian multiplier bootstrap.

3. **Post-Double-Selection, Partialling-Out & Nonlinear GLMs (`pdslasso`, `dsregress`, `poregress`, `xporegress`, `dslogit`, `dspois`, `pdslasso_core::pds`):**
   - Single and multiple endogenous treatments, unpenalized always-included controls, symmetric Halperin–Kaczmarz multi-way HDFE absorption, and diagonally preconditioned Cholesky + iterative refinement with automatic column-pivoted MGS QR fallback for rank-deficient designs.
   - Full publication-grade VCE suite: Homoskedastic, HC0, HC1, HC2, HC3, CRV1 (`cluster`), Bell–McCaffrey CRV2 (`crv2`, exact $O(G k^3)$ compact eigendecomposition), MacKinnon–Nielsen–Webb CRV3 (`crv3`), Newey–West Bartlett HAC (`hac`), and Rademacher wild / wild-cluster bootstrap (`wild`).
   - `dslogit` & `dspois` (Belloni–Chernozhukov–Wei 2016): L1-penalized proximal-Newton GLM with BCH plugin loadings + GLM-weighted treatment `rlasso`, supporting post-double-selection GLM refits and cross-fitted Neyman-orthogonal scores.

4. **High-Dimensional Instrumental Variables (`ivlasso`, `poivregress`, `xpoivregress`, `pdslasso_core::ivlasso`):**
   - Belloni–Chen–Chernozhukov–Hansen (2012) sparse optimal-instrument selection ($p_x \gg n$, $p_z \gg n$), just-identified and over-identified 2SLS, cross-fitted partialling-out IV, first-stage effective $F$-statistics, weak-IV-robust CHS (2015) sup-score test (asymptotic + CCK multiplier bootstrap), and Anderson–Rubin test & exact quadratic 95% confidence interval.

5. **Multi-Learner Cross-Fitted DML Stacking (`ddml`, `pdslasso_core::ddml`):**
   - Ahrens–Hansen–Schaffer–Wiemann (2024) PLR, Interactive Regression (ATE & ATET), PLIV, and Interactive IV (LATE) over OLS, fast Gram-cached CV Ridge, CV-Lasso, CV-ElasticNet, `rlasso`, histogram-split Random Forest, and Gradient-Boosted Trees, combined via Lawson–Hanson NNLS / simplex stacking and Chernozhukov et al. (2018) median-across-splits aggregation.

6. **Real-World Data Ingestion (`pdslasso_core::csv`, `pdslasso_core::basis`):**
   - Native CSV parser with Stata/R missing-value tokens (`""`, `.`, `NA`, `NaN`, `null`), automatic listwise deletion (`extract_complete_cases`), and BCH polynomial + quantile hinge-spline + interaction dictionary expansion (`expand_basis`, CLI `--poly`).

---

## Real Empirical Findings (`data/`)

All datasets are committed under `data/` (`0.71 MiB` total; primary sources, vintage, and SHA-256 checksums documented in [`data/MANIFEST.md`](data/MANIFEST.md)).

### 1. SIPP 1991 401(k) Wealth Effects (`data/sipp1991_401k.csv`, `n = 9,915`, `p = 128` BCH dictionary)

| Estimator | Outcome | Treatment (Instrument) | `pdslasso-rs` Coef | `pdslasso-rs` SE | StataNow 19.5 SE Coef | StataNow 19.5 SE SE | Notes |
|---|---|---|---:|---:|---:|---:|---|
| `dsregress` (BCH plugin) | `net_tfa` | `e401` | `$9,811.05` | `$1,321.38` | `$9,811.05` | `$1,321.38` | Exact match: same 24/128 controls (`rel_diff = 9.21e-10`) |
| `poregress` (BCH plugin) | `net_tfa` | `e401` | `$9,843.21` | `$1,324.87` | `$9,843.21` | `$1,324.87` | Exact match (`rel_diff = 1.06e-09`) |
| `xporegress` (5-fold) | `net_tfa` | `e401` | `$9,869.68` | `$1,393.76` | `$9,365.04` | `$1,355.01` | Different PRNG fold partitions (`seed = 42`) |
| `poivregress` / `ivlasso` | `net_tfa` | `p401` (`e401`) | `$14,137.89` | `$1,897.24` | `$13,953.16` | `$1,910.13` | First-stage `F = 7,529.10` |
| `dslogit` (OR / log-OR) | `pira` | `e401` | `0.078276` (OR `1.0814`) | `0.057949` | `0.089198` | `0.057929` | BCH plugin GLM selection |
| `dspois` (`p = 45` non-`fsize`) | `fsize` | `e401` | `-0.014446` (IRR `0.9857`) | `0.009172` | `-0.013412` | `0.009223` | Excludes `fsize`-derived features |
| `ddml` PLR (5 learners, NNLS) | `net_tfa` | `e401` | `$9,338.80` | `$1,354.58` | — | — | OLS + Ridge + Lasso + RLasso + RF |
| `ddml` Interactive ATE | `net_tfa` | `e401` | `$8,381.09` | `$1,183.06` | — | — | Matches Chernozhukov et al. (2018) |
| `ddml` Interactive IV LATE | `net_tfa` | `p401` (`e401`) | `$12,162.70` | `$1,690.33` | — | — | Matches Chernozhukov et al. (2018) |

### 2. Real Missing-Value Datasets: NLSW 1988 (`data/nlsw88.csv`) & Mroz 1987 (`data/mroz.csv`)

- **NLSW 1988 Union Wage Premium** (`wage ~ union + age + grade + ttl_exp + tenure + south`, clustered by 12 industries; `2,246` total rows -> `393` real missing rows dropped automatically -> `n = 1,853`, $\hat{\beta}_{\text{union}} = 0.755944$):
  - HC0: `0.2102271` | HC1: `0.2106253` | HC2: `0.2107478` | HC3: `0.2112701`
  - CRV1 (`cluster`): `0.4174370` | CRV2 (Bell–McCaffrey): `0.5151853` | CRV3 (MacKinnon–Nielsen–Webb): `0.6800993` | HAC (Bartlett, 4 lags): `0.2202872`
  - Exact parity vs R 4.6.2 (`sandwich` + `clubSandwich`): `<= 5.1e-15` for HC0–HC3/CRV1/HAC and `<= 6.8e-11` for CRV2/CRV3; vs StataNow 19.5 SE: `<= 2.4e-09` for HC1/CRV1.
- **Mroz 1987 Returns to Schooling IV** (`lwage ~ (educ = motheduc fatheduc huseduc) | controls`; `753` total rows -> `325` real missing `lwage` rows dropped -> `n = 428`):
  - `ivlasso` $\hat{\beta}_{\text{educ}} = 0.059207$ (SE `0.024110`, first-stage `F = 215.38`, Anderson–Rubin $\chi^2 = 5.74$, CHS sup-score `2.54`).

---

## Same-Host 5-Engine Benchmarks & Numerical Parity

Measured `2026-12-31T06:03:51Z` on **Apple M4 (10 cores, 16 GiB RAM, Darwin 25.6.0 arm64)** with `rustc 1.101.0`, `Apple clang 21.0.0 (-O3 -mcpu=native)`, `StataNow 19.5 SE`, `R 4.6.2 (glmnet 5.2, sandwich, clubSandwich)`, and `Python 3.12.13 (numpy 2.6.0, scipy 1.18.1, scikit-learn 1.10.0, statsmodels 0.15.0)`. Full machine-verified receipt: [`benchmarks/results.json`](benchmarks/results.json).

### Canonical SIPP 1991 401(k) (`n = 9,915`, `p = 128`, 9-run in-process compute medians)

| Workload | **Rust MT (`pdslasso`)** | Rust 1T | Clang C (`-O3 -mcpu=native`) | R 4.6.2 (`glmnet`/R) | Python 3.12 (`sklearn`) | StataNow 19.5 SE (`timer`) | Rust MT Speedup |
|---|---:|---:|---:|---:|---:|---:|---|
| Lasso ($\lambda = 0.15$) | **20.206 ms** | 18.340 ms | 49.998 ms | 33.000 ms | 904.028 ms | — | **2.47x** vs C, **1.63x** vs R, **44.74x** vs Py |
| Elastic Net ($\alpha = 0.5$) | **10.731 ms** | 8.160 ms | 33.898 ms | 16.000 ms | 40.462 ms | — | **3.16x** vs C, **1.49x** vs R, **3.77x** vs Py |
| `dsregress` (BCH plugin) | **39.326 ms** | 57.263 ms | 71.216 ms | 132.000 ms | 269.113 ms | 456.000 ms | **1.81x** vs C, **3.36x** vs R, **6.84x** vs Py, **11.60x** vs Stata |
| `poregress` (BCH plugin) | **37.859 ms** | — | — | — | — | 460.000 ms | **12.15x** vs Stata |
| `xporegress` (5-fold) | **104.777 ms** | — | — | — | — | 2,424.000 ms | **23.13x** vs Stata |
| `poivregress` (BCH IV) | **65.843 ms** | — | — | — | — | 582.000 ms | **8.84x** vs Stata |
| `dslogit` (BCH Logit) | **516.259 ms** | — | — | — | — | 868.000 ms | **1.68x** vs Stata |
| `dspois` (`p = 45`) | **66.794 ms** | — | — | — | — | 367.000 ms | **5.49x** vs Stata |
| `ddml` PLR (5 learners) | **735.198 ms** | 2,282.794 ms | — | — | 3,097.940 ms | — | **4.21x** vs Py, **3.11x** MT vs 1T (`diff = 0.0`) |

### Large-Scale Real-Data Stress Workload (`n = 198,300`, `p = 128`, `25.38M` cells)

| Workload | **Rust MT (`pdslasso`)** | Rust 1T | Clang C (`-O3 -mcpu=native`) | R 4.6.2 (`glmnet`) | Python 3.12 (`sklearn`) | StataNow 19.5 SE (`timer`) | Rust MT Speedup |
|---|---:|---:|---:|---:|---:|---:|---|
| Lasso ($\lambda = 0.15$) | **239.193 ms** | — | 620.074 ms | 240.000 ms | 6,358.192 ms | — | **2.59x** vs C, **1.00x** vs R, **26.58x** vs Py |
| `dsregress` (BCH plugin) | **822.228 ms** | 1,183.130 ms | 1,322.198 ms | 1,912.000 ms | 3,616.598 ms | 39,165.000 ms | **1.61x** vs C, **2.33x** vs R, **4.40x** vs Py, **47.63x** vs Stata |

End-to-end suite wall-clock totals (including CSV/binary I/O, all warmup + 9 timed iterations, and parity exports): Rust `43.6 s`, Clang C `21.3 s`, R `12.7 s`, Python `56.9 s`, StataNow 19.5 SE `146.7 s`.

### Cross-Engine Numerical Parity Summary (`43` verified checks)

| Engine Pair | Scope | Max Relative Diff | Notes |
|---|---|---:|---|
| Rust vs Clang C (`-O3 -mcpu=native`) | Lasso, ElasticNet, `dsregress` coef & SE | `5.59e-11` | `dsregress` coef `4.49e-14`, SE `2.60e-14` |
| Rust vs Python 3.12 (`sklearn`/`statsmodels`/`SciPy`) | Lasso, ElasticNet, PDS/Logit/Poisson, NLSW HC0–HC3 | `2.27e-09` | OLS/HC0–HC3 `<= 4.2e-15` |
| Rust vs R 4.6.2 (`glmnet`/`sandwich`/`clubSandwich`) | Lasso, ElasticNet, PDS/Logit/Poisson, HC0–HC3, CRV1–CRV3, HAC(4) | `9.58e-08` | HC0–HC3/CRV1/HAC `<= 5.1e-15`, CRV2/CRV3 `<= 6.8e-11` |
| Rust vs StataNow 19.5 SE | SIPP `dsregress`/`poregress` plugin, NLSW OLS/HC1/CRV1 | `8.14e-09` | Exact same 24/128 controls; Stata CSV import is `float32` by default |
| KKT Stationarity & Thread Determinism | Lasso, ElasticNet, `rlasso` (rel to $\text{sd}(y)$), `ddml` 1T vs MT | `2.75e-12` (KKT) / `0.0` (MT) | Zero threading nondeterminism |

---

## CLI Usage

```bash
cargo build --release

# Post-double-selection on real SIPP 1991 401(k) with auto-expanded polynomial/spline/interaction dictionary
./target/release/pdslasso dsregress --input data/sipp1991_401k.csv \
  --y net_tfa --d e401 --x age,inc,fsize,educ,db,marr,twoearn,hown --poly 4 --vce hc1 --pretty

# High-dimensional IV (p401 instrumented by e401) with weak-IV CHS sup-score & Anderson-Rubin CI
./target/release/pdslasso poivregress --input data/sipp1991_401k.csv \
  --y net_tfa --d p401 --z e401 --x age,inc,fsize,educ,db,marr,twoearn,hown --poly 4 --pretty

# Real CSV with missing values (auto-drops 393 missing rows) + Bell-McCaffrey CRV2 cluster SEs
./target/release/pdslasso dsregress --input data/nlsw88.csv \
  --y wage --d union --x age,grade,ttl_exp,tenure,south --cluster industry --vce crv2 --pretty

# Over-identified IV on Mroz 1987 (auto-drops 325 missing lwage rows)
./target/release/pdslasso ivlasso --input data/mroz.csv \
  --y lwage --d educ --z motheduc,fatheduc,huseduc --x exper,expersq,age,kidslt6,kidsge6,nwifeinc,unem,city --pretty

# Multi-learner cross-fitted DML stacking (PLR)
./target/release/pdslasso ddml --input data/sipp1991_401k.csv \
  --y net_tfa --d e401 --x age,inc,fsize,educ,db,marr,twoearn,hown --folds 5 --splits 3 --pretty
```

## Honest Limitations

- **Dense `PreparedX` memory footprint:** `PreparedX` materializes a contiguous `n * p` `f64` matrix (`~203 MiB` at `n = 198,300, p = 128`). While `CscMatrix` is provided in `pdslasso_core::linalg`, the main coordinate-descent path currently operates on dense standardized columns rather than direct CSC sparse sweeps for ultra-sparse `p > 50,000` dummy matrices.
- **Nonlinear GLM IRLS scaling:** `dslogit` runs dense proximal-Newton IRLS sweeps without lazy Gram caching (since working weights $w_i = \mu_i(1-\mu_i)$ vary per iteration), yielding a modest `1.68x` speedup over StataNow 19.5 SE compared to `11.6x–47.6x` on linear/IV/Poisson workloads.
- **No GPU / BLAS external bindings:** Pure `std` Rust with `#![forbid(unsafe_code)]` maximizes portability and zero-dependency safety; very wide dense Cholesky factorizations (`k > 500` selected variables) would benefit from BLAS/LAPACK if dense active sets grow large.

## Local Verification

All checks run 100% locally (zero hosted CI workflows):

```bash
./scripts/verify.sh
```
