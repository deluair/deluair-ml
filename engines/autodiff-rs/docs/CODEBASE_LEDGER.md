# Codebase ledger

## 2026-12-31 · Empirical AD upgrade

The starting revision was `57e0f28`. Release optimization level 3, fat LTO,
one codegen unit, SIMD pairs, reverse sweeps, dense curvature and manual
coloring were already present. The previous timing harness ran a synthetic
four-parameter Euler integration. It omitted R, native CPU flags, real file
input and independent mixed-mode validation.

| Area | Change and invariant | Evidence |
|---|---|---|
| Core dual | Fused affine, product and square updates. Passive seeds skip redundant multiplies. Stable log1p, expm1, sigmoid and softplus rules. | Odd-width SIMD tail, saturated likelihood, tiny argument and curvature tests |
| Core tape | Compact unreachable nodes at recording. Skip reverse work only when the entire adjoint including its tangents is zero. Batch forward Jacobian columns and support weighted Hessian products. | Repeated seeds, stationary-point curvature and rectangular forward/reverse agreement |
| Core checkpoint | Binomial splits replace midpoint recursion. Writable slots exclude the starting state. Stored suffixes replay iteratively near full storage. | Compare step counts with min over k of k + cost(k,s) + cost(n−k,s−1) through 96 steps and 12 slots. Test 10,000 steps with 9,998 slots. |
| Core implicit | Differentiate Ax=b in either direction. Root and checked fixed-point pullbacks validate residual and reciprocal condition number. | Pivoted transpose duality, singular, non-finite, ill-conditioned and unconverged cases |
| Core sparse | Propagate input dependency sets with last-use moves. Union local second-order interactions across reachable instructions. Support time-dependent state patterns with mass diagonals. | All 1,024 simple five-vertex graph patterns with diagonals, repeated outputs and the full Banks path |
| CLI data | CSV, JSON records, gzip and complete-case numeric selection. Store histories column-wise. | Missing fields, non-finite values, malformed input, duplicate headers and both manifest digests |
| CLI fit | Thin SVD pseudoinverse, leverage, robust and clustered errors, Bartlett HAC, fixed-design bootstrap. | Compare HC0–HC3 and HAC(5) with statsmodels, duplicate columns with NumPy least squares, and CRV1–CRV3 with explicit block matrices on 20 groups of 12 real rows. Test bootstrap reproducibility. |
| CLI kernel and audit | One contiguous return stream per industry, register-sized dual state. Independent tape reconstruction, scoped parallel checks, sparse log-variance Jacobian and Hessian. | [Recorded results](../benchmarks/results.json) include all 245 outputs per engine and 196 Rust Hessian-product components. |

### Local verification

`scripts/verify.sh` checks tracked files and workflow exclusions, formatting,
Clippy, 15 integration tests, release builds, both solver examples, SciPy
Rosenbrock parity and the empirical checks. The compiled kernels time only
in-process evaluation. Absolute parity must hold to 1e-10 for each output
and each checksum component. Numerical parity is a gate. Timings are
observations subject to system load. Normal runs keep tracked results intact
and check that the README tables still match them.

The [nlpopt example](../examples/nlpopt.rs) found [0.5, 0.5] with
[7280a05](https://github.com/deluair/nlpopt-rs/tree/7280a0568adba08af1c764b6d0c2d72257942abe).
The [sparse ODE example](../examples/odesde.rs) integrated to
[0.6065306522, 0.3032653647] with
[75293d0](https://github.com/deluair/odesde-rs/tree/75293d0542b1159e562875793ccfce669bad83f7),
within 1e-5 of exp(−½) × [1, ½]. The verification pins those revisions.

### Remaining boundaries

Tape control flow is static. Checkpoint replay requires deterministic steps
with shared parameters. Implicit solves use dense LU. Pattern discovery may
retain algebraic cancellations. Sparse planning and SVD allocate at setup.
The measured ratios apply to the forward variance kernel alone. The NumPy
and R references use explicit tangent equations. No claim is made about
third-party automatic differentiation compilers or full solver throughput.
