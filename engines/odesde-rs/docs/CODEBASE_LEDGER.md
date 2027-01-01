# Codebase ledger

## Module map

| Path under crates/ | Responsibility |
|---|---|
| `odesde-core/src/lib.rs` | Adaptive mesh, nonuniform BDF weights, implicit tableaux, Newton assembly, dense interpolation, events and fixed-step ROS2 kernels |
| `odesde-core/src/linear.rs` | Pivoted dense elimination and restarted GMRES with true residual checks |
| `odesde-core/src/init.rs` | Semi-explicit index-one projection and index-two hidden constraint |
| `odesde-core/src/sensitivity.rs` | Row-major tangent matrix and reverse-time continuous adjoint |
| `odesde-core/src/sde.rs` | Path-indexed streams, Milstein variants, Fourier areas, SRIW1 and scoped workers |
| `odesde-cli/src/main.rs`, `odesde-cli/src/bin/bench.rs` | Forced relaxation CLI and in-process timers |
| `odesde-cli/src/lib.rs`, `odesde-core/src/uncertainty.rs` | Daily return panels, fixed-step filters and sampling errors |

## Verified 2026-12-30 (America/New_York)

Local `scripts/verify.sh` passed release build, formatting, Clippy with warnings denied, seven unit tests, six integration tests and the README example. No hosted workflow files. Primary evidence is in [accuracy.rs](../crates/odesde-core/tests/accuracy.rs), the module tests and [results.json](../benchmarks/results.json).

- Radau quadrature integrates monomials through degree four. Internal rows integrate through degree two. Mesh refinement checks orders five and two on exponential decay. BDF reached order five on forced relaxation. The controller is independent of [CVODE's BDF implementation](https://sundials.readthedocs.io/en/latest/cvode/Mathematics_link.html).
- All four methods passed the dense and Krylov zero-crossing checks and the direct CSR heat eigenmode check. The latter uses the exact discrete Laplacian eigenvalue, avoiding spatial discretization error in the comparison.
- BDF and Radau passed singular-mass tests on $x'=-z, z=x^2$ and $x'=z, x=\sin t$. The second system requires $z=\cos t$. Forward and adjoint terminal derivatives match the exponential solution.
- The geometric Brownian motion check compares each terminal state to the exact solution using its own Brownian increment. Separate tests check Itô isometry for noncommuting fields, identical output across worker counts and stiff drift damping.
- After warmup, nine trials per kernel matched fixed-step endpoint and checksum bits across Rust, Clang, Python and NumPy. SciPy Radau has a separate analytic endpoint check. The [measurement script](../benchmarks/check.py) refreshes both the JSON and README table.

## Open limits

As of 2026-12-30, dense output does not enforce algebraic constraints between nodes. Events are observational. Sensitivities cover smooth ODEs without resets. No general index reduction, stochastic adaptivity or trajectory checkpointing is implemented. Timings apply to the measured host and kernels only.

## Verified 2026-12-31 (America/New_York)

- [Data manifest](../data/MANIFEST.md) records the 202610 French archive. Decimal comparisons covered the staged file, all 330,652 returns and 6,748 dates, then the committed CSV. Header order and dates agree. No source missing codes occur. The CLI reads CSV and JSON through the same per-series validation. Full-panel reports agree byte for byte. A separate local check on a six-session extract confirmed missing-value counts and duplicate-date rejection.
- [Adaptive core](../crates/odesde-core/src/lib.rs) now uses the BDF predictor-correction divisor $1+\alpha(1-z_{old})$ in normalized mesh coordinates. BDF history and interpolation accumulate differences from the latest state. ESDIRK solves its two implicit stages sequentially. ROS2 reuses the dense factors or converted CSR matrix. Step underflow checks both possible rounded midpoints. Solver counters include rejected attempts.
- [Linear systems](../crates/odesde-core/src/linear.rs) include column-pivoted Householder QR with threshold $n\epsilon$ times the largest initial column norm. Deficient corrections fail. NumPy SVD and QR reported ranks 8 and 49 for the squared-return Gram matrices over the first eight sessions and the full history. The full-rank relative residual is in results.json.
- [DAE initialization](../crates/odesde-core/src/init.rs) uses pivoted QR and residual-decreasing backtracking. Radau stores the five internal samples of its two half-steps for piecewise cubic interpolation. At $t=0.37$ in the ledger's two DAE examples, default Radau plus projection gave index-one state error below $3\times10^{-7}$ and index-two visible and hidden residuals below $10^{-9}$. Event detection still uses the unprojected interpolant. The adjoint supplies the block Jacobian directly. SDE paths reject repeated internal timestamps, cap workers at available parallelism and scale implicit convergence tolerances before summation.
- [Uncertainty](../crates/odesde-core/src/uncertainty.rs) is specific to a scalar mean. [Local verification](../benchmarks/check.py) checks HC0–HC3, year CRV1–CRV3, Bartlett HAC and the pairs bootstrap against NumPy using leave-year-out means, a moving-sum convolution and bootstrap multiplicities. HAC lags count observed sessions.
- [Benchmarks](../benchmarks/results.json) include 2,645,216 panel updates, a separate adaptive Radau shock scenario and the two synthetic regressions. Scalar affine weights agreed with direct ROS2 to within $9\times10^{-16}$ across the forced trajectory. Scalar forcing setup moved outside all fixed-step timers, so those timings are not comparable to the prior run. No Rscript on PATH. No claims about SUNDIALS or Julia performance.
