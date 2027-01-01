# mgcv-rs engineering ledger

## Module map

| Path | Responsibility |
|---|---|
| `crates/mgcv-core/src/lib.rs` | Column validation, penalty embedding, model prediction and posterior envelopes |
| `basis.rs` | Training constraints, cubic and radial bases, graph penalties and tensor margins |
| `family.rs` | Independent log likelihoods and four link derivatives, compound Poisson series and beta polygammas |
| `likelihood.rs` | Grid grouping, bounded design chunks, Gaussian sufficient statistics and descending Breslow risk sets |
| `inference.rs` | Conditional score covariances, leverage, cluster corrections, HAC and multiplier draws |
| `kernel.rs` | Additive lower-triangle and score accumulation with a macOS Accelerate path |
| `math.rs`, `selection.rs` | Symmetric eigenvectors, Cholesky solves, null-space rotation, PIRLS and outer Newton or BFGS |
| `crates/mgcv-cli/src` | CSV and JSON fit command and separate in-process benchmark binary |
| `benchmarks/`, `scripts/verify.sh` | Independent SciPy checks, C reference, measured results and local release gate |

## Verified 2026-12-30

- Training columns and prediction rows use zero-based predictor indices. Each penalty occupies its own square block in coefficient space. The intercept is unpenalized and omitted for Cox.
- Repaired penalty block slicing and the sign of the deviance derivatives. Independent SciPy cardinal cubics and two-point curvature integration reproduce Gaussian coefficients, effective degrees of freedom and selection objectives. Both optimizers are checked against scalar minimization for REML, ML and GCV.
- Corrected sensitivity to predictor units by normalizing each penalty and isolating the common null space. Cubic smoothing weights transform by the cube of the predictor multiplier. The gate checks multipliers 0.001, 100 and 10,000 against the original fit.
- Release tests use [survival::aml](https://github.com/therneau/survival/blob/master/data/cancer.rda) for tied and censored Cox score parity, a rank-one simultaneous band and perturbed-fit checks of Gaussian, binary and Cox outer derivatives.
- The Python gate checks fixed-weight score equations for all seven independent non-Gaussian families, graph contrasts, spline and tensor fits, and mode preservation after repeating a discretized binary panel to 1,000,302 rows with proportional penalty scaling.
- [Kernel receipts](../benchmarks/results.json) contain raw nanoseconds, medians, host versions and full-output SHA-256 values. The four outputs must match byte for byte before regeneration. The benchmark times the weighted equations only.
- R and SAS parity remain unverified. Large coefficient counts remain constrained by dense linear algebra. No hosted CI is configured.

## Verified 2026-12-31

- [Data provenance](../data/MANIFEST.md) covers 6,748 dates and 49 daily return columns in the October 2026 CRSP extract. Checked every date, header and return against the value-weighted table in the French archive, including conversion from percentage points to fractions.
- The CLI streams quoted CSV into complete-case columns, parses JSON arrays and objects and counts omissions. Its column selector orders response, Cox status if applicable, predictors and optional cluster. The core accepts only finite complete columns. Cluster IDs follow retained row order.
- A streamed triangular factor and pivoted QR of the common penalty null space remove redundant unpenalized axes. Rank counts identified directions including those supported by penalties. The inverse and posterior simulator preserve zero variance along dropped axes. Cox projects out constant directions on informative risk sets.
- `inference.rs` keeps posterior and score covariances separate. Checked linear HC0–HC3, Bartlett HAC and CRV1 against statsmodels. Checked CRV2 and CRV3 against observation-space cluster matrices. The seeded multiplier dispersion check uses a relative Monte Carlo tolerance of 0.1. The Gaussian year random intercepts agree with a dense indicator model at fixed penalty.
- Categorical gridding is rejected, including graph margins in tensors. Unused columns no longer split independent groups. Beta groups retain both log sums. Multivariate thin-plate selection anchors the affine span before sampling to avoid diagonal-only Cartesian subsets. Constant binary and all-zero count responses are rejected.
- The single B-spline path uses four active values per observation and 14 sums per span. The raw basis includes the constant direction. The fitter transforms its equations back to the intercept and constrained basis. Large independent likelihoods use ordered reduction of up to four scoped workers. Cox uses its own serial risk-set path.
- The [measurements](../benchmarks/results.json) supersede the repeated Wisconsin kernel timings. Timed inputs comprise 330,603 industry and adjacent-date pairs at each spline width. Both native references use matched span kernels and CPU tuning. The gate checks every engine pair and an independent compensated reference at absolute tolerance 1e-10. Full fixed-penalty binomial scores use independent SciPy curvature quadrature. The repeated Wisconsin workload is only a discretization consistency check.
- Open limitations include dense solves, conditional inference, fixed family nuisance parameters and no general residual correlation structure. Rscript was absent on the measured host. R mgcv and SAS fit parity remain unverified.
