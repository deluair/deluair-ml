# Codebase ledger

## Module map

Paths below are relative to `crates/optmodel-core/src` unless qualified.

| File | Responsibility | Invariant |
|---|---|---|
| `expr.rs` | Postfix tape, reusable scalar stack, sparse second-order jets | Hessian keys satisfy i ≤ j. Product diagonals include both cross terms. |
| `lib.rs` | Bounds, residuals, degree checks, sparse LDLᵀ screening, HiGHS and Clarabel adapters | Integer restrictions are never silently relaxed. Cone slack is b − Ax. |
| `sqp.rs` | Elastic QPs, ℓ₁ backtracking, projected stationarity | Convergence requires small step, primal violation, complementarity and projected gradient. |
| `network.rs` | Integer network simplex with a rooted spanning tree | Each pivot preserves balance and respects capacities. Positive final artificial flow means infeasibility. |
| `decomposition.rs` | Benders separation and Dantzig–Wolfe column insertion | Add violated cuts or columns with c − πᵀa below negative tolerance. Oracle validity is a caller contract. |
| `kernel.rs` | Capped diagonal QP via safeguarded Newton, SIMD and scoped row blocks | Output respects box bounds and the checked budget residual. |
| `panel.rs` | CSV and JSON panels, optional gzip | Complete cases only. Keep row order, report rejected rows and reject nonfinite numeric inputs. |
| `tracking.rs` | SVD tracking fit and coefficient uncertainty | Use retained rank for residual degrees of freedom. CRV2 and CRV3 solve in the retained singular subspace. |
| `crates/optmodel-cli/src` | Postfix parser, file commands and benchmark | Timers exclude input preparation, serialization and checksumming. |

## Resolved 2026-12-31

- Replaced the synthetic allocation timing with the [daily industry panel](../data/MANIFEST.md). Verified every scaled observation, industry label and date against the value-weighted block of the 202610 archive. The input contains 6,748 dates and 49 industries. The source ZIP changes over time.
- Replaced fixed bisection with a bracketed active-slope Newton update. Four lanes accumulate clipped weights and free inverse curvatures. The Rust loop stores the current weights during reduction. The C reference materializes weights after convergence. Both parallel paths give one contiguous block to the caller and one to each additional thread.
- A direct binary64 equality count missed one lower and one upper tie. The verification script now brackets each multiplier in integer basis points and reconstructs weights with a common integer denominator for each day. Exact counts sum to 330,652. Compensated cap addition also admits a unit budget with ten 0.1 caps.
- AD now evaluates reciprocal powers before multiplying, avoiding overflow of squared denominators. A release probe at 1e155 retained −1e−310 for both the log second derivative and reciprocal first derivative. SQP reuses gradient and radius buffers, moves the objective Hessian and rejects nonfinite starts and trial merits.
- Network pivots maintain tree edge indices. Only the tree edges are visited when rebuilding adjacency. Pricing still scans arcs. Dantzig–Wolfe combines duplicate entries before both pricing and insertion. A negative-cost column with cancelling ±1e16 coefficients now reports unboundedness in the one-row master.
- `Model::violations` evaluates the original bounds, integrality, equalities, inequalities and cones. `Model::solve` rejects nonfinite solutions and absolute primal violations above 1e−6. SQP retains its own convergence criteria.

## Verification receipt, 2026-12-31

`scripts/verify.sh` passed locally on Apple M5 Max. Rustfmt, release Clippy with warnings denied and 17 release integration tests passed. No hosted workflow is required or checked in.

- [Integration tests](../crates/optmodel-core/tests/optimization.rs) check closed-form and finite-difference derivatives, LP dual signs, integer optima, cone geometry, convexity rejection, local NLP solutions, failure statuses, decomposition callbacks and allocation parity with the general QP solver.
- Network checks compare 80 deterministic instances to HiGHS LP solutions, including conservation, capacities and cost. Separate cases cover insufficient capacity and negative cycles.
- [Cross-language checks](../benchmarks/check.py) compare CLI solutions with SciPy LP, MILP and nonlinear minimization, and an analytic SOC norm. SciPy and the Rust interface both use HiGHS for linear optimization.
- [Measurement receipt](../benchmarks/results.json) records nine whole-panel kernel times after two warmups for each implementation. All measured weights, multipliers, normalized weighted checksums, stationarity and budget residuals pass an absolute 1e−10 gate. Rust and Clang use native CPU tuning. NumPy uses batched Newton and SciPy uses independent Brent solves. Rscript was absent from PATH. The recorded medians apply to the capped allocation kernel only.
- The tracking gate compares HC0–HC3, Bartlett HAC and CRV1 with statsmodels. CRV2 and CRV3 use an independent observation-space eigensolve in NumPy. A repeated predictor checks the minimum-norm solution against NumPy least squares. The pairs bootstrap check covers seed reproducibility and finite positive errors. The file check compares missing values in JSON and CSV.
- A separate CLI spot check on 2001-09-17, the largest cross-industry return range in this extract, compared the two simplex strategies and integer selection with sorting the best 25 returns. Objective errors were below 2e−16. The general conic QP differed from the specialized projection by 3.94e−12 in objective and 6.12e−8 in maximum weight. The timed kernel parity threshold applies only to the implementations in the receipt.
- The local gate checks tracked runner files and hosted workflows. Default runs write fresh measurements under `target/` and check the saved README tables. `RECORD=1` regenerates the receipt and tables.

## Open limits, 2026-12-31

The tracking design and its SVD are dense. The general optimization paths do not use that rank filter. Very ill-scaled inputs may fail the absolute feasibility check. SQP provides local stationarity only. The checks do not establish exhaustive cut coverage, SAS language compatibility or throughput on arbitrary sparse models.
