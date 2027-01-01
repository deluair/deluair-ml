# autodiff-rs

A dependency-free Rust core for differentiating smooth real-valued models. Use dual numbers for a handful of directions, record a tape for reverse sweeps, or recover sparse derivatives directly in solver order. File readers and statistical examples live in a separate crate.

## Quick start

Add `autodiff-core` from `crates/autodiff-core` as a path dependency.

```rust
use autodiff_core::{Coloring, Dual, Tape};

fn main() {
    let f = Tape::record(2, |x| vec![x[0] * x[0] * x[1]]);
    let x = [2.0, 3.0];
    let mut g = [0.0; 2];
    assert_eq!(f.gradient(&x, &mut g, &mut f.work()), 12.0);
    assert_eq!(g, [12.0, 4.0]);

    let mut hv = [0.0; 2];
    f.hvp(&x, &[1.0, -1.0], &mut hv, &mut f.work());
    assert_eq!(hv, [2.0, 4.0]);

    let plan = Coloring::for_hessian(&f);
    let mut values = vec![0.0; plan.nnz()];
    let mut work = f.work::<Dual<2>>();
    plan.evaluate(&f, &x, &[1.0], &mut values, &mut work);
    assert_eq!(values, [6.0, 4.0, 4.0]); // CSR omits the structural zero
}
```

### Command line

```sh
cargo build --release
target/release/autodiff -1.25 1
panel=data/ff49_daily_2000_2026.csv.gz
target/release/kernel "$panel" Banks Food
target/release/audit "$panel" Banks
target/release/fit "$panel" HC3 Banks Insur Fin
target/release/fit "$panel" HAC:5 Banks Insur Fin
```

`kernel FILE [COLUMN ...]` returns one loss and four sensitivities per series plus nine timings. `audit FILE SERIES` computes independent reverse derivatives on every column and emits sparse derivatives for the named series. `fit FILE METHOD RESPONSE PREDICTOR ...` includes an intercept.

Use a headered CSV or a JSON array of objects, optionally gzip compressed. For example, `[{"date":"2026-10-29","Banks":0.0151},{"date":"2026-10-30","Banks":-0.0134}]` works with `kernel returns.json Banks`. Without a selection the reader takes all columns except `date`. Use decimal returns, ordered oldest first. Empty fields, NA, N/A, NaN, null, a single dot and absent JSON values drop the entire selected row. JSON NaN must be quoted. The CLI reports dropped rows. Time steps and HAC lags count retained rows. Malformed numbers and infinities fail.

## Empirical results

The [October 2026 French industry panel](data/MANIFEST.md) contains 49 value-weighted daily returns from January 3, 2000 through October 30, 2026. The benchmark evaluates one-step variance forecasts, using the entire history once per sample.

For return r, set q = (10r)². The loss is the time average of (h − q)², evaluated **before** updating h. Start each industry at h = 0.01 and update

```text
h_next = ω + α q + γ q 1[r < 0] + β h
(ω, α, γ, β) = (0.0005, 0.05, 0.08, 0.86)
```

These fixed parameters make the derivative calculation reproducible. At this point Coal had the largest mean loss and Food the smallest. The negative average ∂ω means that a small increase in the variance intercept would lower mean loss locally. Neither the loss ranking nor the illustrative regression establishes predictive performance.

<!-- results -->

On Apple M4, each sample processed 330,652 returns. The speedup column divides each median by the Rust median.

| Engine | Median ms | Rust speedup | Max absolute error | Max checksum error |
|---|---:|---:|---:|---:|
| Rust | 0.405834 | 1.00× | 0 | 0 |
| Clang | 0.437000 | 1.08× | 0 | 0 |
| NumPy | 41.100917 | 101.28× | 6.94e-17 | 2.78e-17 |
| R | 14.282942 | 35.19× | 6.94e-17 | 2.78e-17 |

The checksum averages each of the five outputs across industries. Errors use Rust as the reference. The full comparison covers all 245 outputs.

| Series | Mean loss | ∂ω | ∂α | ∂γ | ∂β |
|---|---:|---:|---:|---:|---:|
| Food | 0.00080251 | -0.00152749 | -0.00066555 | -0.00063097 | -0.00019678 |
| Banks | 0.01505279 | -0.12856440 | -0.02151588 | -0.01305512 | -0.01324457 |
| Gold | 0.02623617 | -0.29537368 | -0.02648026 | -0.01430752 | -0.02148635 |
| Coal | 0.05343785 | -0.47152138 | -0.08720448 | -0.04636714 | -0.06234206 |
| All 49 | 0.00803298 | -0.09743799 | -0.00868971 | -0.00543226 | -0.00633045 |

The largest absolute difference from the separate reverse sweep was 1.11e-15. The Hessian-vector check against NumPy complex-step differentiation differed by at most 3.66e-15.

For the Banks log-variance path, the full CSR checks gave the following results.

| Matrix | Structural entries | Colors | Max absolute error |
|---|---:|---:|---:|
| Hessian | 20,242 | 3 | 4.44e-16 |
| Jacobian | 13,495 | 2 | 0 |

A separate OLS regression of daily Banks returns on Insur and Fin used 6,748 complete days and had rank 3.

| Term | Coefficient | HC3 standard error |
|---|---:|---:|
| Intercept | -0.00005137 | 0.00009798 |
| Insur | 0.43774357 | 0.02771736 |
| Fin | 0.58496062 | 0.01803176 |

<!-- /results -->

### What the timings cover

[Raw measurements and versions](benchmarks/results.json) include nine in-process samples after three warmups per engine. Each timed call returns the full panel of losses and gradients. Parsing, transposing, process startup, audit calculations and output serialization are outside the timers. Rust and C use one thread, four derivative lanes, fused operations and one contiguous history at a time. Rust uses native CPU targeting with optimization level 3, fat LTO and one codegen unit. The Apple Clang build uses `-O3 -mcpu=native`.

NumPy and base R vectorize over industries and loop over dates using analytic sensitivity recurrences. The compiled kernels propagate dual values. The ratios describe this workload on one shared machine. Sub-millisecond differences can change with clock frequency and load. The comparison excludes tape construction, solver runtime, and third-party AD systems such as JAX.

The independent audit records each series on a Wengert tape, then computes gradients and Hessian products in direction (0.001, 0.1, −0.1, 0.05). Four scoped workers split the histories. For the sparse check, the unknowns are daily log variances z. Each output is ½(zᵢ + qᵢ exp(−zᵢ) + (zᵢ − zᵢ₋₁)²), omitting the first difference on day one. At zᵢ = log(0.01 + qᵢ), the verifier compares the Jacobian and the Hessian of the summed outputs against analytic entries and checks every CSR index.

## Differentiation and solver interfaces

- `Dual<N>` uses paired NEON or SSE2 lanes on supported systems and a scalar tail. `scale_add`, `mul_add` and `square_add` implement fused rules. Supported tape operations include arithmetic, negation, exp, ln, sqrt, sin, cos, tanh, exp_m1, ln_1p, sigmoid and softplus.
- `Tape::record` removes unused instructions. Reuse a workspace per thread. `forward` accepts dual inputs. `jacfwd` batches columns, while `jacobian` reuses one primal sweep across reverse seeds. `vjp` accumulates repeated outputs. `weighted_hvp` differentiates a fixed linear combination of outputs. Dense `hessian` uses ceil(n/N) forward-over-reverse batches. Dense outputs are row-major.
- `Checkpoints::new(&step, slots).backward(point, steps, terminal, out)` reverses a deterministic transition with inputs [state…, shared parameters…]. A binomial schedule trades saved states for recomputation. `evaluations()` counts forward calls including replay. Zero slots imply quadratic work.
- `Lu::tangent` solves A dx = db − dA x. `Lu::adjoint` returns db = A⁻ᵀg and dA = −db xᵀ. For x = F(x,p), `checked_fixed_point_adjoint` solves (I − Fₓ)ᵀλ = g. For R(x,p) = 0, `root_adjoint` returns −RₚᵀRₓ⁻ᵀg. Both take a converged point, absolute residual tolerance and minimum reciprocal infinity condition number. Dense partial-pivoted LU avoids unrolling iterations.
- `Coloring::for_jacobian` and `for_hessian` derive conservative structural patterns. Explicit patterns are also supported. Curtis–Powell–Reid column compression separates columns sharing a row. Star coloring recovers symmetric entries from an endpoint with a unique neighbor of the requested color. `csr()` exposes zero-based offsets and columns.
- [nlpopt-rs](examples/nlpopt.rs) uses Jacobian triplets and lower-triangle Lagrangian Hessian triplets with weights [1, λ…]. [odesde-rs](examples/odesde.rs) uses `for_ode` on [state…, time] with an identity mass diagonal and a zero time tangent.

### Regression diagnostics

`fit` uses a thin SVD with cutoff ε max(n,p) σ₁. It reports minimum-norm coefficients, rank, retained condition number, maximum leverage, residual sum of squares and standard errors. Under rank deficiency these errors refer to the minimum-norm solution. Individual aliased coefficients lack separate identification.

| Method | Convention |
|---|---|
| HC0, HC1, HC2, HC3 | Sandwich, residual degrees-of-freedom correction, or leverage adjustment by √(1−h) or 1−h |
| HAC:5 | Bartlett weights through five lags, no degrees-of-freedom correction |
| CRV1:group | Numeric cluster column, G/(G−1) × (n−1)/(n−rank) |
| CRV2:group | Identity working covariance, block inverse square root adjustment |
| CRV3:group | Block inverse adjustment, (G−1)/G scaling |
| bootstrap:999 | Fixed-design centered residual bootstrap, SplitMix64 seed 42, sample standard deviation |

The bootstrap assumes exchangeable errors. Clustering is one-way. Singular leverage adjustments, insufficient groups and exhausted residual degrees of freedom produce errors.

## Local verification and limits

Run `./scripts/verify.sh` with stable Rust, Clippy, rustfmt, Git, Clang and Python 3.10+ with NumPy, SciPy and statsmodels. Set `PYTHON` to the interpreter path if needed. R runs when `Rscript` is on PATH. The first run fetches two pinned solver revisions under `target/` unless `NLPOPT_RLIB` and `ODESDE_RLIB` point to compatible release libraries. All tests execute locally. Fresh results go to `target/results.json`. Use `./scripts/verify.sh --record` to replace the tracked report and README tables.

Re-record when control flow changes. Use positive batch widths and correctly sized buffers. Floating-point domain errors can propagate. Manually supplied patterns must include entries that vanish only at some points. Automatic discovery can overestimate the nonzero pattern after algebraic cancellation, and dense supports can require quadratic storage. The checked implicit routines require a locally invertible state derivative. A small residual alone does not establish a unique root.

[Codebase ledger](docs/CODEBASE_LEDGER.md) · [MIT license](LICENSE)
