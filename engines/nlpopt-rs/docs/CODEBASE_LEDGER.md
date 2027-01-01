# Codebase ledger

## Verified 2026-12-30

`crates/nlpopt-core/src/lib.rs` validates finite starting points, bound dimensions and option ranges before dispatch. All callbacks use f64. The Jacobian stores zero-based (constraint, variable, value) entries. The Hessian stores the lower triangle of the Lagrangian. Equalities precede nonnegative inequalities. Variable bounds are separate.

| Module | Computation | Absolute stopping residual |
| --- | --- | --- |
| `ip.rs` | Slack barrier, filter and correction, restoration, sparse LDLᵀ with inertia checks and refinement | Maximum stationarity, slack feasibility and complementarity error |
| `box_solver.rs` | Breakpoint search, compact BFGS and reduced Newton system | Infinity norm of the projected gradient mapping |
| `sqp.rs` | Cholesky transformation, active-set projection, elastic fallback, damped BFGS | Maximum projected stationarity, violation and inequality complementarity error |
| `trust.rs` | Symmetric sparse product and reusable truncated CG workspace | Gradient infinity norm |

## Verified 2026-12-31

### Solver changes

- `ip.rs` previously stacked one dual variable per finite bound. The Newton solve now eliminates ordinary bound multipliers into the primal diagonal and recovers them after refinement. Fixed bounds remain equalities. The symbolic LDLᵀ analysis is reused only for identical dimensions and sorted index pairs, including duplicates. Trial Jacobian index errors propagate through restoration and line search. Strict initialization uses adjacent representable floats, and the fraction-to-boundary sign check avoids a product that can underflow.
- `box_solver.rs` bypasses the breakpoint scan with empty history, scales the initial unbounded search trial and reuses the three curvature sums in the newest Gram block.
- `sqp.rs` normalizes transformed rows before shifting the offsets and accumulates norms with hypot. Projecting the gradient directly avoids cancellation from subtracting nearly equal iterates at large coordinates.
- `trust.rs` compares both sphere intersections on negative curvature, caches the Hessian across rejected trials and uses eight independent partial sums plus scalar tails. A completed interior step can pass a roundoff check if the predicted change and absolute objective difference are at most 64 machine epsilons times the absolute objective and the gradient infinity norm more than halves. This resolved a stalled 2002 Banks fit.
- The release profile already specified level 3, fat LTO and one codegen unit. Local verification adds native CPU targeting to both compiled kernels.

### Inputs and models

- The dependency-free core retains its callback API. `crates/nlpopt-cli/src/fit.rs` handles headered CSV and JSON records, missing fields, SVD reduction, inference and annual penalized log-variance fits. The four least squares formulations differ in their constraints. Only the unrestricted fit includes an intercept and supports standard errors. Rank-deficient unrestricted fits use the minimum-norm solution.
- [Data provenance](../data/MANIFEST.md) covers all 330,652 returns. The verifier checks the committed SHA-256 before parsing. The 2026 sample ends in October. The variance model treats adjacent retained observations as one step. The input must already be chronological.
- The old benchmark used a fixed tridiagonal matrix and a constant right-hand side. Its Clang loop computed curvature separately. The current comparison uses one distinct Hessian and gradient per industry-year, generated once for all engines. Both native implementations use the same reductions, buffers sized to the longest window and identical input bytes. All timings are in-process milliseconds per pass.

### Verification evidence

[Recorded results](../benchmarks/results.json) include nine samples per engine and the Python, Rust, Clang and host versions. The verifier checks all four Rosenbrock solutions against SciPy to 1e−10 absolute coordinate tolerance. It checks the Banks fits against statsmodels, SciPy NNLS and simplex face enumeration. The JSON check omits three records using three missing-value representations and duplicates a real predictor under an alias to check rank loss.

HC0–HC3, five-lag Bartlett HAC and calendar-year CRV1 agree with statsmodels. Direct cluster-block eigendecompositions check CRV2 and leave-year-out refits check CRV3. Every analytic standard error difference is below 1e−10. The seeded pairs bootstrap is checked for repeatability only.

All 1,323 nonlinear paths converged in 9–13 iterations. Independent evaluation of the gradient gave a maximum absolute component below 1e−11. The timed first-step comparison checks every coordinate against a banded direct solve. Rust and Clang output hashes match. NumPy and SciPy differ from Rust by less than 1.2e−13 per coordinate. Rscript was unavailable on PATH.

### Open limitations, 2026-12-31

- High impact for ill-conditioned KKT systems. Natural-order LDLᵀ still lacks numerical pivoting and fill-reducing ordering. Pattern changes can grow sparse buffers. Regularization and refinement cannot guarantee a usable direction.
- Medium impact for large dense models. SLSQP requires quadratic storage, L-BFGS-B sorts finite breakpoints and the CLI materializes the design. JSON input is read as a complete array. Bootstrap refits repeat the SVD.
- Benchmark scope. All timed steps are interior. The local tests cover negative curvature, boundary exits, restoration, dependent constraints, fixed coordinates and history rollover. No whole-suite speed comparison against Ipopt, KNITRO, SNOPT or HSL is established.

`scripts/verify.sh` runs locally. Standalone rustdoc links the debug library to avoid release LTO bitcode linkage issues. The default run checks the saved README tables and reruns numerical validation. `NLP_RECORD=1` updates both tables and the JSON.
