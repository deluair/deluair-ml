# Codebase ledger

## 2026-12-31 | Empirical benchmark and estimator review

Verified baseline `951c085` on main. The old receipt covered three wall-time runs of synthetic data with a different scikit-learn pipeline. Release optimization, fat LTO, one codegen unit, scoped tree workers and column-major training features were already present.

### Resolved

- The estimation CLI accepted JSON only. It now maps named numeric CSV columns, drops incomplete training rows jointly, and rejects unknown CATE methods. The storage reader recognizes Stata missing codes. Forest APIs still require finite matrices.
- PO was labeled as potential outcomes. [Stata's manual](https://www.stata.com/manuals/causalcate.pdf) defines partialing out. PO now uses the residual forest. The plug-in learner moved to `t`. Training folds lacking treatment variation fail. Missing DR OOB estimates no longer silently fall back to in-sample predictions.
- Cross-fitting no longer computes unused nuisance OOB predictions. DR uses the implied marginal mean from the two arm means and the propensity. Regression and causal split histograms use bounded stack arrays. IV workers reuse traversal buffers and cached leaf moments.
- Cluster sampling now splits whole clusters between roles. A singleton sampled cluster contributes estimation observations only. IJ counts a sampled cluster once, applies its correction before rescaling and returns undefined variance for a full census. ATT and ATC normalize by observed group counts. Continuous-treatment aggregation uses the residual slope.
- Replaced the hidden ridge fallback in projection inference with scaled reorthogonalized pivoted QR. Aliases are explicit. BLP Wald degrees of freedom use retained slopes. A singular GATES contrast covariance yields an undefined joint test. CLAN accepts clustered contrasts.
- Policy search reuses child order buffers, handles adjacent floating-point values, removes the absolute improvement cutoff and recomputes reward from returned actions. The former depth-three cap is now a recursion guard at 64.

### Verification scope

The initial independent SciPy comparison found a 3.84e-9 absolute discrepancy in the GATES contrast p-value. The complementary error function now uses the upper incomplete gamma ratio. The joint and contrast tests agree with direct inverse-variance and normal calculations to within 2.45e-15 on SIPP.

The [manifest](../data/MANIFEST.md) pins the empirical files. The [receipt](../benchmarks/results.json) records all seven timings per comparison, system and package versions, reference vectors and discrepancies. Binary score moments are checked against individually evaluated held-out scores. The depth-four policy check uses the first 16 SIPP observations with age and education, minimum leaf size two and DR rewards in thousands of dollars. The simulation check remains separate from measured performance.

The projection check uses SIPP participation on eligibility, education and family size with an intercept. The checks compare HC0–HC3, lag-four HAC and CRV1 with statsmodels, CRV2 with a thin SVD and CRV3 with explicit leave-one-cluster-out refits. Age groups exercise the algebra only. The wild bootstrap check is a simulation tolerance against HC0. A duplicate education column checks alias handling.

The numeric CSV path dropped exactly 9,430 missing arrival delays and retained 327,346 rows. A JSON check with missing fields in different rows retained 989 of 992 sampled SIPP observations with clusters aligned. A single-arm sample and more folds than clusters both returned errors. Matched Rust and C kernels interleave eight independent regions of whole folds while preserving row-to-fold mapping.

The longer native batches retained the same scores and standard errors. Both native programs used 50,000 fits per SIPP batch and 2,000 per flight batch. The timing receipt preserves the original shorter measurements and separate one-fit process walls. The large kernel reached near parity with Clang. The SIPP forest speed ratios against R and Python remained below 10×.

### Open limitations

- **High, inference.** IJ may truncate at zero. With 300 trees, age, income, education and family size, and predictions on the first eight training records, one causal and five IV standard errors hit zero. Outcome is net assets in thousands of dollars. Treatment is eligibility for the causal fit and participation instrumented by eligibility for IV. These are numerical smoke checks. They do not validate coverage. BLB still uses half the between-group variance with a lower floor when the corrected estimate is nonpositive.
- **High, identification.** There is no repeated-split inference, uniform confidence band, survey weighting of the CATE pipeline or weak-IV robust test. The earnings and asset relationships are observational. Automatic propensity clipping can conceal poor overlap.
- **Medium, scale.** The large workload benchmarks the saturated categorical estimator. There is no five-engine continuous forest parity claim. Exact policy search can become impractical on high-cardinality covariates. CSV input is numeric, one record per line. Selected training rows are materialized in memory.
