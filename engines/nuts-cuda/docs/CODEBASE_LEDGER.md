# Codebase ledger

## VERIFIED 2026-12-31

Baseline `08d56c9` used a generated 600-row Gaussian model and external process timings. The release profile already set optimization level 3, fat LTO and one codegen unit. The previous Python comparison used a single timed process. The previous verification gate also scanned ignored runner output. The new gate limits the leakage scan to Git-visible content and rejects tracked runner files or hosted workflows.

| Area | Findings and changes | Verification |
|---|---|---|
| Source | [FF49](../data/MANIFEST.md) has 330,603 lagged rows. The staged decimal returns matched all 330,652 value-weighted source cells after unit conversion. | Decimal comparison against the October 2026 ZIP and SHA-256 of compressed and uncompressed extracts |
| Input | Inline JSON and CSV share complete-case selection. Group labels retain string identity. Scaled, twice-orthogonalized pivoted QR rejects rank-deficient fixed designs. | CLI checks with missing cells, a collinear lag copy and the complete panel |
| Model | Corrected tape coefficient offsets after variadic operations, stick-breaking near saturated correlations, ordinal gap cancellation and Cox profile hazards. Removed the unidentified Cox intercept. Validate binomial counts, positive priors and auxiliary families. | Existing finite-difference and parameterization checks, plus full-panel gradient comparison |
| Gaussian | For an intercept and one slope, store centered means, slope and residual norm per group. The matching random block shares fixed columns. Preserve original rows for prediction and LOO. | [Measured component errors](../benchmarks/results.json) vs direct sums and Clang |
| Sampling | Corrected NUTS epsilon search sign, kinetic energy accounting and chain thread limits. Reuse velocity and momentum storage. ChEES counts attempted steps and resets averaging after the mass update. Pathfinder separates random streams, scales its first steps and excludes invalid draws. | Correlated Gaussian, conjugate and hierarchical release checks. Seven repeated seeded panel fits per sampler |
| GPU | [Metal worker](../scripts/metal.swift) accepts centered moments and chain packets via pipes. NUTS pilot supplies initial position, step size and diagonal mass. GPU evolves whitened momenta, CPU computes endpoint energy. | Metal device on Apple M5 Max, gradient preflight, zero post-warmup divergences, posterior agreement via MCSE |
| Diagnostics | Preserve odd draws for moments and omit the middle only for splitting. Mean MCSE uses raw split ESS. Report undefined constant-chain diagnostics. PSIS selects the upper tail, caps at the raw maximum and flags unestimable tails. Likelihood blocks target 64 MiB with one column minimum. | Analytic leave-one-out release check and an empirical Agric 2000 fit with 251 observations, 4 chains, 300 warmup and 750 retained draws each. All 251 k estimates were at most 0.5 |
| Sensitivity | Pooled balanced-panel OLS uses an orthonormal two-column design, cluster matrix corrections, date HAC and whole-group bootstrap. | Independent matrix implementation and identical cluster picks in [benchmark runner](../benchmarks/run_benchmarks.py) |

## Open limits, 2026-12-31

- High for forecasting. FF49 residual independence is a modeling assumption. The HAC sensitivity permits date-level dependence. No predictive or causal conclusion follows from the in-sample regression.
- Medium for scale. Other likelihoods can require observation-sized tape storage. NUTS still allocates recursive tree states. ChEES creates scoped workers per iteration. Blocked PSIS bounds matrix memory while retaining substantial computational cost.
- Medium for portability. Only the specialized Gaussian HMC integrator uses Metal. CUDA and GPU tree building remain unsupported. Rscript was absent on the measuring host, so the optional base R comparator remains unverified. No Stan or SAS speed or posterior-equivalence claim.
- Medium for inference. Diagnostics summarize population and scale parameters. Group latent draws require separate review. Pathfinder ELBO uses an unnormalized target and is unsuitable for comparing model evidence.

## Local gate, 2026-12-31

VERIFIED with `./scripts/verify.sh` using Python 3.12.14 and NumPy 2.6.0. Formatting, strict Clippy, release tests, Ruff, empirical gradient checks, live kernel comparisons, sampler diagnostics and README consistency passed. Release measurements and checks run sequentially because the writer replaces the reference JSON only after all fits complete.
