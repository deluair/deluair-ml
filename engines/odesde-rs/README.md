# odesde-rs

Pure Rust integrators for stiff ODEs, constant-mass DAEs and Itô SDEs. The numerical core uses only the Rust standard library. The CLI uses csv and serde_json for file input. Computation uses `f64`.

## Getting started

Run the forced relaxation problem $y'=-1000(y-\cos t)-\sin t$, $y(0)=1$. The CLI reports the endpoint, error against $\cos t$, accepted and rejected steps, and highest order used.

```sh
cargo run --release -p odesde-cli -- radau 4 1e-7
```

Choose `bdf`, `radau`, `esdirk` or `ros2`. For other models, depend on `odesde-core` and supply an RHS that writes every output entry.

```rust
use odesde_core::{solve, Error, Options};

fn main() -> Result<(), Error> {
    let decay = |_: f64, y: &[f64], dy: &mut [f64]| dy[0] = -2.0 * y[0];
    let path = solve(&decay, 0.0, 2.0, &[1.0], Options::default())?;
    let mut sample = [0.0];
    path.at(0.5, &mut sample)?;
    let half_life = path.crossings(|_, y| y[0] - 0.5)?[0];
    assert!((half_life - 0.5 * 2.0_f64.ln()).abs() < 1e-4);
    Ok(())
}
```

## Methods

| Method | Step and error control |
|---|---|
| BDF | Orders 1–5. Differentiate the interpolant on the actual time mesh and solve $M\sum_j\alpha_j y_{n+1-j}=h f_{n+1}$. A polynomial predictor estimates error after startup. Accepted streaks permit order increases and large errors reduce order. |
| Radau IIA | Three-stage, order-five L-stable collocation. Coupled Newton solves $M(Y_i-y_n)=h\sum_j a_{ij}f_j$. The endpoint uses the final stage. |
| ESDIRK | Three stages of order two. The explicit first stage leaves two sequential state-sized Newton solves with implicit diagonal $1-1/\sqrt{2}$. |
| ROS2 | Two linearly implicit stages reuse a factorization of $M-h(1-1/\sqrt{2})J$. `ModalRos2` caches stability factors for independent constant linear modes. `AffineRos2` caches left and right forcing weights for a constant scalar rate. |

The one-step methods compare a full step with two half steps, keep the latter and divide the difference by three, conservatively allowing for stiff order reduction in Radau. Error weights are `atol + rtol * max(abs(old), abs(new))`. The controller uses the weighted RMS norm. Local tolerances do not bound global error.

- **Linear systems.** Supply a row-major Jacobian through `System` or use central differences. Choose pivoted LU, column-pivoted Householder QR or restarted, right-preconditioned GMRES. `Linear::PivotedQr` rejects deficient systems and `Solver::rank()` exposes the estimated rank. The CLI accepts `dense`, `qr` or `krylov` after the tolerance and reports nonlinear iterations, Jacobian evaluations, linear solves and dense factorization counts. `solve_sparse` accepts mass and Jacobian values on a shared CSR pattern and assembles stage blocks directly in CSR.
- **DAEs.** Use `solve_mass` with Radau or BDF for singular matrices. For $M=\mathrm{diag}(I,0)$, `consistent` solves $g(t,x,z)=0$ for index one. For index two it first adjusts specified components of $x$ to satisfy $g(t,x)=0$, then solves $g_t+g_x f=0$ for $z$.
- **Dense output and events.** Interpolation uses the BDF history, a separate collocation cubic for each accepted Radau half-step or a quadratic through half-step values. `projected_at` applies the same damped constraint solve as initialization to a dense DAE sample. Ordinary `at` returns the unprojected interpolant. `crossings` bisects sign changes after integration. Tangencies and multiple roots inside one step can be missed. Limit `max_step` for fast crossings.
- **Sensitivities.** For ODEs, `forward` integrates $S'=J S+f_p$. For a terminal objective, `adjoint` solves $-\lambda'=J^T\lambda$ along the stored trajectory and integrates $f_p^T\lambda$. The returned parameter gradient assumes fixed initial data and no explicit objective dependence on parameters.
- **Stochastic paths.** Implement `sde::Ito<N, M>` and call `sde::ensemble`. Milstein adds $\sum_{j,k}(Dg_k)g_j I_{jk}$ to Euler–Maruyama. Noncommuting noise uses a truncated Fourier approximation of Lévy areas. Drift-implicit Milstein solves the endpoint drift by Newton. Rößler SRIW1 targets strong order 1.5 with one Brownian driver. Both Milstein variants target order one under regularity assumptions.

## Daily industry returns

The [committed panel](data/ff49_daily_2000_2026.csv) covers 6,748 trading sessions from 2000-01-03 through 2026-10-30. It contains 330,652 value-weighted daily returns across 49 industries. The [manifest](data/MANIFEST.md) identifies the October 2026 CRSP vintage, the Kenneth R. French archive and the checksums.

```sh
cargo run --release -p odesde-cli -- panel data/ff49_daily_2000_2026.csv
cargo run --release -p odesde-cli -- uncertainty data/ff49_daily_2000_2026.csv 20 999 42
cargo run --release -p odesde-cli -- radau 4 1e-7 qr
```

Use a CSV with a `date` header followed by unique series labels, or a `.json` array of rows with the same header as its first row. Supply increasing YYYYMMDD dates and decimal returns. Blank cells, JSON null, NA, N/A, NaN and null strings are skipped per industry. Its clock advances only on observed returns. Duplicate dates, infinities, malformed rows and entirely missing series fail. Convert source-specific numeric missing codes before ingestion.

For each industry, `panel` holds the squared return $u=r^2$ constant for one trading session and solves $q'=(u-q)/\tau$ from zero at eight time constants, 1 through 128 sessions in powers of two. The fixed-step ROS2 kernel caches the response to a unit input and advances all eight filters together. It reports the final second moments and sums over all post-step values. The full history requires 2,645,216 state updates. Filters describe the sample and depend on the chosen time constants.

The table ranks the five highest root mean square (RMS) daily returns. The filtered column takes the square root of the final 16-session state. Neither quantity is annualized. The standard error applies to the raw mean squared return, in squared decimal units.

`uncertainty` estimates sampling errors for the intercept-only mean of squared returns. The example uses Bartlett HAC with 20 observation lags and 999 whole-calendar-year bootstrap draws with seed 42. HC1 and HC2 coincide for a sample mean. For year score $s_g$, share $p_g$ and sample size $n$, CRV1 scales the sum of squared scores by $G/(G-1)$, CRV2 weights each square by $1/(1-p_g)$ and CRV3 uses $(G-1)/(G(1-p_g)^2)$. Divide by $n^2$ and take the square root. Year clustering assumes independence across years. The bootstrap resamples the observed years, including partial years. These estimates do not quantify integration error.

<!-- timings -->

| Industry | Daily RMS | Minimum (date) | Maximum (date) | Final filtered RMS, τ = 16 | HAC SE of mean square |
|---|---:|---:|---:|---:|---:|
| Coal | 3.1661% | -19.33% (2008-10-15) | 21.34% (2008-10-13) | 2.2782% | 7.27061e-05 |
| Gold | 2.5273% | -14.16% (2008-10-22) | 25.59% (2008-11-21) | 2.6498% | 3.94618e-05 |
| FabPr | 2.2730% | -30.65% (2022-11-09) | 15.79% (2020-03-24) | 1.7228% | 4.00764e-05 |
| Steel | 2.2436% | -15.90% (2008-10-15) | 20.26% (2008-10-13) | 2.3028% | 4.06439e-05 |
| Autos | 2.1916% | -14.73% (2020-03-16) | 19.50% (2025-04-09) | 2.0966% | 3.42422e-05 |

The highest cross-industry mean squared return was 0.0150283961 on 2020-03-16. Its prior sample mean was 0.0002738603. Both are in squared decimal returns.

### Same-host medians

| Problem | Engine | ms | Time / Rust | Max absolute difference | Checksum difference |
|---|---|---:|---:|---:|---:|
| Panel ROS2 | Rust | 0.34279 | 1.00× | 0 | 0 |
| Panel ROS2 | Clang | 0.48400 | 1.41× | 0 | 0 |
| Panel ROS2 | Python | 39.90375 | 116.41× | 1.78e-15 | 1.14e-13 |
| Panel ROS2 | NumPy | 7.15363 | 20.87× | 1.78e-15 | 1.14e-13 |
| Panel ROS2 | SciPy lfilter | 10.44154 | 30.46× | 4.44e-14 | 0 |
| Shock Radau | Rust | 0.66592 | 1.00× | 0 | 0 |
| Shock Radau | SciPy Radau | 20.81938 | 31.26× | 1.08e-13 | 2.15e-13 |
| Forced | Rust | 0.23783 | 1.00× | 0 | 0 |
| Forced | Clang | 0.19900 | 0.84× | 0 | 0 |
| Forced | Python | 4.16208 | 17.50× | 0 | 0 |
| Forced | NumPy scalar | 8.38933 | 35.27× | 0 | 0 |
| Forced | SciPy Radau | 18.83596 | 79.20× | 4.33e-11 (analytic) | n/a |
| Heat | Rust | 0.06104 | 1.00× | 0 | 0 |
| Heat | Clang | 0.08900 | 1.46× | 0 | 0 |
| Heat | Python | 2.66542 | 43.67× | 0 | 0 |
| Heat | NumPy | 0.54371 | 8.91× | 0 | 0 |
| Heat | SciPy Radau | 11.03167 | 180.72× | 7.77e-16 (analytic) | n/a |

Measured 2026-12-31 UTC on Apple M5 Max, arm64. Rscript was absent from PATH.

<!-- /timings -->

[Raw measurements](benchmarks/results.json) include all timed runs, compiler flags, hardware, versions, checksums, endpoints and all 49 industry summaries. Times are in-process medians of nine runs after one warmup. A ratio above one means Rust was faster. The Rust build uses native CPU instructions and fat LTO. Clang uses `-O3 -mcpu=native -ffp-contract=off` on arm64. The two compiled panel kernels explicitly fuse the same multiply-add. Preprocessing, I/O, process startup and result formatting are outside the timers.

- **Panel ROS2** uses the full return history. The compiled loops stream one industry at a time and retain eight states and sums. NumPy updates the panel by date. SciPy's `lfilter` computes the equivalent recurrence and materializes paths. Parity covers every terminal state and every path sum, plus the checksum over all 784 values.
- **Shock Radau** initializes eight states at the sample peak in cross-industry mean square. They relax toward the pre-peak mean with the same time constants for 32 sessions. This is a model scenario. Both Rust and SciPy time adaptive integration with dense output and analytic Jacobians, first step 0.001, relative tolerance $10^{-9}$ and absolute tolerance $10^{-13}$. All eight endpoints are checked against the exact exponential solution.
- **Forced and heat** are synthetic regression cases. The scalar run advances 131,072 ROS2 steps to $t=16$ with precomputed forcing and constant affine stage weights. Heat advances 128 independent sine modes $y_k'=-k^2 y_k$ from $1/k^2$ for 1,024 steps to $t=1/32$ with cached factors. The fixed-step engines must match endpoint and checksum bits. SciPy Radau in these two rows solves a different adaptive problem configuration, so only its analytic endpoint error is shown. Its relative and absolute tolerances are $10^{-9}$ and $10^{-11}$.

The absolute parity gate is $10^{-10}$. Agreement across implementations does not imply that the discretization error is that small. For example, the fixed-step forced endpoint has an absolute error of about $2.58\times10^{-7}$. These timings do not measure general nonlinear sparse solves or SDE ensembles.

## Scope and verification

Integration runs forward in time. Dense trajectories grow with accepted steps. DAE initialization requires locally solvable constraints and a nearby guess. Events are observational. SDEs use fixed steps and return terminal states in path order. Noncommuting paths use as many Fourier modes as steps, so their work is quadratic in step count. Choose state dimensions that fit the worker stack.

Run `./scripts/verify.sh` with stable Rust, rustfmt, Clippy, Clang, Git and Python 3.11+ with NumPy and SciPy. The script prefers `$PYTHON`, then the staged scientific environment, then `python3`, with uv as a dependency fallback. It includes R when `Rscript` is on PATH. Running it refreshes the JSON and tables, checks numerical parity, and rejects hosted workflows and tracked runner files. See the [verification ledger](docs/CODEBASE_LEDGER.md). MIT licensed.
