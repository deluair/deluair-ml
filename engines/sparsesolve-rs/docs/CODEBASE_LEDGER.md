# Codebase ledger

## Local review on 2026-12-31

The starting release profile already had level 3 optimization, fat LTO and
one codegen unit. The previous verifier timed natural-order grid substitutions,
used rounded integer solution checksums and compiled C without native CPU
tuning. It did not time factorization, run R, test file input, or exercise
changing empirical weights. The grid, transport and KKT examples remain as
correctness tests. The timing suite uses the [FF49 panel](../data/MANIFEST.md).

## Implementation map

| Path under crates | Responsibility and invariants |
| --- | --- |
| sparsesolve-core/src/lib.rs | Finite square CSC, CSR conversion and stable triplet reduction. Explicit zeros retain structure. Reusable analysis compares both pointer and row arrays. |
| sparsesolve-core/src/ordering.rs | AMD and COLAMD degree bounds with clique absorption, dense pruning and bucket updates. Recursive BFS separators with AMD leaves. New positions map to original indices. |
| sparsesolve-core/src/chol.rs | Tree reach, fundamental supernodes, scatter and contribution maps. Dense trailing updates use 24-column tiles. Mixed solves use diagonal equilibration, normalized RHS, f32 factors and f64 residuals. A correction that changes no component stops refinement. |
| sparsesolve-core/src/ldl.rs | Bunch–Kaufman and rook pivot searches, scaled 2×2 solves, signed static shifts and dynamic replacements in original coordinates. Inertia describes the perturbed operator. |
| sparsesolve-core/src/lu.rs | Gilbert–Peierls DFS and row-element multifrontal LU, packed spans, pivot-checked numeric replay. Transpose solves reverse the swap sequence. Interleaved RHS reuse each sparse coefficient. BlockLu rejects off-block edges before scoped parallel solves. |
| sparsesolve-core/src/chain.rs | Positive definite bands at offsets 0 and ±stride. Reusable reciprocal pivots and negative multipliers, or fused factorization and solve using caller scratch. The stride equals diagonal length minus lower band length. |
| sparsesolve-core/src/diagnostics.rs | Residual, infinity-norm backward error and max componentwise error using two length-n buffers. Zero rows with zero RHS contribute zero. |
| sparsesolve-cli/src/lib.rs | Header and shape checks, JSON and CSV parsing, strict coordinate systems, missing-aware weighted chain assembly. |
| sparsesolve-cli/src/regression.rs | Dense nalgebra SVD, pseudoinverse influence columns, HC0–3, CRV1–3, Bartlett HAC and deterministic wild bootstrap. Cluster eigenproblems are rank-sized. |
| sparsesolve-cli/src/bin | Public command and internal in-process timing driver. Binary benchmark fixtures are trusted temporary files made by check.py. |

## Verification

- `scripts/verify.sh` rejects hosted workflows and tracked runner artifacts,
  checks formatting and Clippy, runs the locked release tests, builds native
  Rust and Clang, and executes the Python harness with BLAS limited to one thread.
- Fourteen integration tests cover storage validation, singular and shifted
  pivots, LU replay, permutations, adjoints, block boundaries, multiple RHS,
  conditioning, backward errors, cross-tile Cholesky, mixed scaling, and
  strided solves compared with general sparse Cholesky.
- `benchmarks/check.py` exercises six CLI solvers under four orderings,
  CSV/JSON failure cases, interpolation over gaps, collinear predictors,
  coefficient names, and NumPy comparisons for nine inference settings.
- [Results](../benchmarks/results.json) include the hardware, tool versions,
  input and assembled digests, raw per-call times, full-precision checksums,
  solution differences and residuals. R uses Matrix. The independent C
  network solve consumes SuperLU triangles. C and Rust validate block
  boundaries before splitting work. Timing includes thread launch and joins.
- `scripts/check_archive.py` verified the staged extract's values against
  the pinned publisher archive. `scripts/render_results.py` regenerates
  both README tables from the JSON.

## Remaining limits

The empirical workloads favor strided and block-diagonal systems. Performance
on unstructured fill, large fronts, pivot-heavy indefinite systems and vendor
PARDISO is unmeasured. Symbolic construction stores filled patterns.
Multifrontal LU uses single-pivot fronts. LDLᵀ updates ordered maps and
allocates as fill changes. General factorization is serial. Condition estimates
are heuristic and the refinement tolerance is normwise. File adapters
materialize the table. Dense SVD is intended for relatively few regressors.
