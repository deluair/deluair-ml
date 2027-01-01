# Codebase ledger

## VERIFIED 2026-12-31 (America/New_York)

- The [manifest](../data/MANIFEST.md) identifies the exact DML SIPP and French daily archive inputs. Verified all 9,915 SIPP records against the Stata source and 330,652 returns against the October 2026 value-weighted table, including the percent-to-fraction conversion.
- The SIPP file is ordered by eligibility. The first 5,000 rows cannot identify eligibility. The [replication](../benchmarks/empirical.py) permutes the sample using seed 2021 before splitting. The CLI preserves complete-case file order. CSV, JSON records and gzip use named columns. Missing values are counted, malformed fields fail.
- The core now depends on nalgebra and rand. The CLI adds csv, serde_json and flate2. The older dependency-free description below is historical. The dense OLS path retains singular directions, checks estimability on deficient designs and uses PRESS for Jackknife+ and minmax. Empty sets count as width zero. HC0–HC3, Bartlett HAC, CRV1–CRV3 and IID pairs bootstrap affect coefficient errors only. CRV3 uses unscaled cluster deletion.
- Fixed equal fractional weights yielding an infinite cutoff, weight overflow, rank boundaries, repeated minmax selection and unnecessary rolling work on ties. Weights use a common scale with compensated prefix and suffix sums. Online updates interleave deletion and insertion searches. EnbPI rescales means on overflow.
- [Verification record](../benchmarks/results.json) covers the same-host ACI workload for 49 chronological series, one and four native workers, NumPy and Python bisect. The earlier GDP timing grid is retired. The GDP fixture still checks CLI semantics. The benchmark excludes file parsing, compilation and process startup. Nine runs follow two warmups. All measured engines have the same binary64 endpoint SHA-256. Rscript was absent and R remains unverified.
- Local checks compare HC, HAC and CRV1 with statsmodels, CRV2/3 with independent block eigendecompositions, PRESS with explicit refits, CQR with NumPy and sensitivity bounds with an exhaustive score search. Maximum recorded absolute error is below 1e-10 in the stated units. Bootstrap checks cover positive SEs only. No training-exclusion, ignorability or time-series coverage assumptions are verified by the harness.
- Run `./scripts/verify.sh` to repeat verification without rewriting tracked results. Use `--record` to save a fresh measurement. Verification checks the README against the recorded tables, blocks hosted workflows and rejects tracked runner debris.

## Historical verification 2026-12-30 (America/New_York)

- `crates/conformal-core/src/lib.rs` implements finite-sample order statistics, split, signed CQR, Jackknife+, minmax and CV+. Held-out residuals must align with the training exclusions of the corresponding test predictors. The plus workspace reuses both endpoint buffers.
- `causal.rs` sorts scores once, accumulating lower prefixes and strict upper suffixes for logarithmic weighted queries. Treatment effects always subtract control from treated. Sensitivity bounds follow [Jin, Ren and Candès](https://arxiv.org/abs/2111.12161).
- `online.rs` maintains FIFO and sorted copies of the same scores. ACI updates after prediction. EnbPI expects row-major predictions and exclusion masks and rejects rows lacking out-of-bag members.
- `crates/conformal-cli/src/main.rs` parses whitespace rows. The Rust core has no third-party dependencies. `benchmarks/kernel.rs` is a separate binary.

## Verification receipts

`scripts/verify.sh` exited 0 on 2026-12-30 local time. Formatting, Clippy with warnings denied, release build and five release integration tests passed. The tests cover tied rolling ranks, uniform weighting and infinity, empty signed bands, factual effect signs and nesting, and adaptive recovery from both extreme levels.

`benchmarks/check.py` checked every CLI method, six invalid-input cases and exact rolling endpoint parity with Clang, NumPy and SciPy. The GDP sign partition checks causal arithmetic only. It carries no treatment interpretation. The [measurement record](../benchmarks/results.json) uses UTC and includes raw timings, tool versions and SHA-256 digests. The [input](../benchmarks/realgdp.txt) is the unmodified third column of [statsmodels v0.14.4 macrodata](https://github.com/statsmodels/statsmodels/blob/v0.14.4/statsmodels/datasets/macrodata/macrodata.csv), excluding the header.

No hosted workflows. Local verification cannot establish model training exclusions, exchangeability or the validity of supplied density bounds.
