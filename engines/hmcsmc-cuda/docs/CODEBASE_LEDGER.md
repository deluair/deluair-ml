# Codebase ledger

## Baseline review

At `1044469` the two-crate workspace ran inference on CPU. The release profile already specified optimization level 3, fat LTO and one codegen unit. The old Apple M5 receipt timed three subprocess launches per engine on generated logistic and conjugate models, accepted 2% relative Monte Carlo disagreement and had no R or C baseline. The original generator, NumPy simulator and CLI bench mode remain available for development. They do not feed the empirical receipt.

The early CLI accepted a preset or graph with embedded arrays. The graph schema is a fixed list of likelihoods and priors. It does not compile arbitrary programs. The tape stores intermediate values, so complexity follows the number of scalar operations. Recursive NUTS copies trajectory states. ChEES previously cloned three proposal vectors per chain per iteration. SMC created several particle-length vectors for each temperature trial. Diagnostics evaluated every autocovariance lag, materialized the entire pointwise likelihood matrix and could report success for a constant parameter.

## Changes and checks

| Location | Implementation | Evidence |
|---|---|---|
| `data/`, `empirical.rs` | Header and record ingestion, gzip decompression, complete-case counts, SVD rank, standardized columns and minimum-norm regression | Quoted CSV, null JSON fields, constant and duplicate columns, wide matrices, bad records and both real files in `tests/empirical.rs` |
| `empirical.rs` | HC0–HC3, Bartlett HAC, cluster corrections and fixed-scaling pairs bootstrap | Singleton-cluster identities, HAC lag zero, singular cluster rejection, repeatability and statsmodels HC0–HC3, HAC and date-clustered CRV1 comparisons |
| `regression.rs` | Known-scale normal and Student-t models with pointwise, tape and fused tempered evaluations | Reverse-mode comparisons, scalar versus batched leapfrog, reversibility, two-observation evidence and deletion identity |
| `ad.rs`, `models.rs` | Stable positive Bernoulli margins, fused tempered logistic score, LKJ normalization and beta-distributed partial correlations, graph scale and outcome validation | Tape checks, extreme logits and graph prior support tests |
| `hmc.rs`, `chees.rs`, `math.rs` | Reuse momentum, covariance and proposal buffers, compute U-turn products without velocity allocations, use metric velocity in the ChEES derivative | Conjugate, Eight Schools, SIPP and warm-start tests |
| `smc.rs` | Reuse an exponentiation buffer during ESS search, remove forced minimum temperature jumps, honor resampling thresholds, invert the weighted empirical CDF and subsample LOO across the entire cloud | Thread invariance without resampling, 100,000-particle HMC and RWMH log Bayes factor test, SIPP stage history |
| `vi.rs` | Antithetic reparameterization draws, relative Cholesky rows, learning-rate decay, independent common draws for checkpoint selection and curvature-adjusted Pathfinder centers | Analytic SIPP moments and the VI integration suite |
| `diag.rs` | Stop autocovariances at the first nonpositive Geyer pair, reject constant or nonfinite parameters, evaluate PSIS in observation blocks | Conjugate LOO, GPD tests and analytic SIPP LOO |
| `metal/` | Swift Metal bridge, reverse sweep over affine residuals and squared norm, slice NUTS doublings, ChEES proposals and SMC mutation | The Python driver compares GPU sample means and SDs to the Rust analytic result, including both mutation families |
| `benchmarks/`, `examples/trajectories.rs` | Timed Rust, Clang, NumPy and R integrations with matching empirical data, step counts, prior and starting states | Raw trial times, full-state error, arithmetic checksums and binary hashes in `results.json` |

## Numerical conventions

For Gaussian regression let q be the coefficient vector divided by the observation scale. The prior is standard normal. QR reduces the augmented matrix [X, y/scale] to R, preserving squared residual norms. For the posterior, append the identity penalty rows with zero response and triangularize again. The inverse coefficient factor maps independent normal noise to posterior draws. Evidence combines the observation normalizer, residual penalty and factor log determinant. The deletion calculation uses the diagonal of the Bayesian hat matrix and fixes the design transformation across folds.

The OLS cluster estimators use residuals by group. CRV1 applies G/(G−1) times (n−1)/(n−rank). CRV2 and CRV3 apply powers −1/2 and −1 of the within-group residual projection block. A thin SVD of the corresponding rows of the design's left singular vectors avoids building a large group projection. CRV3 multiplies the covariance by (G−1)/G. Bootstrap samples that lose rank fail explicitly.

For the integration benchmark, epsilon is 0.25 divided by the square root of n. The Student-t score for standardized residual r is 5r/(4+r²). Each worker takes dynamic groups of independent trajectories. Eight-lane column slices feed independent partial sums. The C reference uses the same partition and lane width. Python and R evaluate the whole batch with matrix operations. All four consume the same inputs, including the Gaussian initial momenta. The harness independently checks the SIPP scaling and fit using pandas, NumPy and statsmodels. The 1e-10 gate is on deterministic states. Monte Carlo accuracy, finite differences and float32 GPU results have separate checks.

## Remaining limits

- Only the compact Gaussian backend runs on Metal. The general Rust tape, optimization and diagnostics are CPU operations. GPU warmup uses a shared step size and ensemble covariance. Its NUTS variant uses a slice and endpoint displacement. CPU NUTS uses multinomial weighting and accumulated momentum.
- The fast batch integrator currently specializes in four slopes and an intercept. Other dimensions use general inference. NUTS tree nodes, retained draws, some tape operations and L-BFGS covariance construction still allocate. Dense metrics and full-rank VI use quadratic storage. CSV designs and JSON records must fit in memory.
- PSIS limits its scratch matrix to about one million doubles or a single column. Custom models without a block override recompute their full pointwise likelihood per block. SMC LOO uses at most 2,000 systematically resampled particles and does not adjust for ancestry.
- SMC requires draws from the actual normalized prior. Graph priors with incompatible constraint support are rejected for SMC. A custom closure must match its declared isotropic Gaussian sampler. Monte Carlo evidence can vary materially by seed. Repeated runs are appropriate for consequential Bayes-factor comparisons.
- The fitted examples use fixed scales and observational data. Eligibility is not randomized. Industry-day errors can be dependent. Neither example supplies an identification strategy, a forecast backtest or a general performance ranking.

Run `./scripts/verify.sh` from a local checkout. The script checks repository hygiene, formatting, lint, release tests, measured parity, saved timings and README table consistency. It creates no hosted workflow.
