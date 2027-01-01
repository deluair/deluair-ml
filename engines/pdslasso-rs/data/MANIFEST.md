# Empirical Data Manifest

All datasets committed under `data/` are real, public empirical microdata widely used in econometrics benchmarks and causal inference replication studies. Total committed size is `747,026` bytes (`0.71 MiB`).

## Datasets

| File | Primary Source & Vintage | Rows | Cols | Complete Rows | Missing Cells | Size (bytes) | SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|
| `data/sipp1991_401k.csv` | U.S. Census Bureau Survey of Income and Program Participation (SIPP), 1991 wave; Poterba, Venti & Wise (1995), Chernozhukov & Hansen (2004), Belloni, Chernozhukov & Hansen (2014), Chernozhukov et al. (2018) | 9,915 | 14 | 9,915 | 0 | 510,098 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| `data/nlsw88.csv` | U.S. Bureau of Labor Statistics National Longitudinal Survey of Young Women (NLSW), 1988 wave; exported via StataNow 19.5 SE (`sysuse nlsw88`, `export delimited ..., nolabel`) | 2,246 | 17 | 1,848 | 412 (`union`: 368, `tenure`: 15, `industry`: 14, `occupation`: 9, `hours`: 4, `grade`: 2) | 138,150 | `76796f2ad83fad9d01cf77d134f07f1c6ee743bf9c240ae9c2e5cd712a63cfc8` |
| `data/mroz.csv` | Panel Study of Income Dynamics (PSID), 1975 wave (1976 interview); Mroz (1987, *Econometrica* 55(4): 765–799), Wooldridge *Introductory Econometrics* | 753 | 22 | 428 | 650 (`wage`: 325, `lwage`: 325 for non-working women) | 98,778 | `d3337cd32d7845484b6924b03dfc8408a89769139baacea23447bfa6243d5c90` |

## Canonical Specifications Used in Benchmarks & Empirical Verification

1. **SIPP 1991 401(k) (`data/sipp1991_401k.csv`, `n = 9,915`):**
   - **High-dimensional dictionary (`p = 128`):** Built deterministically from the 8 baseline household covariates (`age`, `inc`, `fsize`, `educ`, `db`, `marr`, `twoearn`, `hown`) via standardized polynomials (up to degree 4 for continuous `age`, `inc`, `educ`, `fsize`), piecewise linear spline knots at empirical quintiles/deciles, and all pairwise interactions — mirroring Belloni–Chernozhukov–Hansen (2014) and Chernozhukov et al. (2018).
   - **Linear causal (`dsregress`, `poregress`, `xporegress`, `ddml` PLR / Interactive ATE):** Outcome `net_tfa` (net total financial assets, USD), treatment `e401` (401(k) eligibility).
   - **Instrumental variables (`ivlasso`, `poivregress`, `xpoivregress`, `ddml` PLIV / Interactive IV LATE):** Outcome `net_tfa`, endogenous treatment `p401` (401(k) participation), excluded instrument `e401` (plus `e401` interacted with covariates for high-dimensional optimal-instrument selection).
   - **Nonlinear GLMs (`dslogit`, `dspois`):** Binary outcome `pira` (IRA ownership) on `e401` (`dslogit`); count outcome `fsize` (family size) on `e401` controlling for the remaining covariates (`dspois`).
   - **Large-scale real-data stress workload (`n = 198,300`, `p = 128`):** Generated deterministically in memory / temp staging during benchmarking by 20x stratified replication of the 9,915 SIPP households with tiny orthogonal continuous perturbations (`1e-3 * sd` on continuous covariates) so every engine solves an authentic `198,300 x 128` high-dimensional problem (`25.38M` design entries) without committing large files to git.

2. **NLSW 1988 (`data/nlsw88.csv`, `n = 2,246`, `1,848` complete cases):**
   - Outcome `wage`, treatment `union`, cluster/FE `industry` (12 industries) and `occupation` (13 occupations). Tests native listwise deletion of real missing cells, HDFE absorption, and CRV1 / CRV2 / CRV3 / HC0–HC3 covariance parity against R (`sandwich`, `clubSandwich`) and StataNow 19.5 SE.

3. **Mroz 1987 (`data/mroz.csv`, `n = 753`, `428` working women):**
   - Outcome `lwage` (325 real missing rows automatically dropped), endogenous treatment `educ`, excluded instruments `motheduc`, `fatheduc`, `huseduc`, controls `exper`, `expersq`, `age`, `kidslt6`, `kidsge6`, `nwifeinc`, `unem`, `city`. Tests real missing-value handling, over-identified 2SLS, weak-IV Anderson–Rubin & CHS sup-score diagnostics, and `dslogit` on binary `inlf` (`n = 753`).
