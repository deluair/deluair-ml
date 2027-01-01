# Deluair Econometric ML, Bayesian Inference & Numerical Solvers (Rust)

20 pure-Rust engines for causal and statistical ML (GRF, Causal Forest, BART/BCF, conformal prediction, PDS/HDM-LASSO, penalized GAMs), Bayesian sampling (Dynamic HMC/NUTS, ChEES-HMC, SMC), and numerical solvers (MILP, conic/NLP optimization, stiff ODE/SDE, autodiff, sparse direct solvers).

Part of the **Deluair Quantitative Software Stack** (`deluair-suite` v0.3.1, live WebAssembly workbench at [deluair.com/tools](https://deluair.com/tools)).

## Verified Benchmark Summary

- **Engines included:** 20
- **Median speedup vs Python:** 56.5x (n=20, max 72069.7x)
- **Median speedup vs Stata:** 466.1x (n=2, max 884.5x)
- **Median speedup vs R:** 40.4x (n=8, max 2306.5x)
- **Unified CLI / WASM / Python / Stata / R / MCP:** [`deluair/deluair-suite`](https://github.com/deluair/deluair-suite)

## Quickstart

```bash
# List all engines in this domain repository
make list

# Run local structural verification (0 hosted CI minutes)
sh scripts/verify.sh

# Build and test any individual engine (example: autodiff-rs)
make test ENGINE=autodiff-rs
```

## Engine Catalog

| Engine | Measured Speedup | Host | Description |
| :--- | :--- | :--- | :--- |
| [`autodiff-rs`](engines/autodiff-rs) | 35.2x vs R, 101.3x vs Python | Apple M4 | A dependency-free Rust core for differentiating smooth real-valued models. Use dual numbers for a handful of direct |
| [`bartbcf-rs`](engines/bartbcf-rs) | 15.7x vs Python | Apple M5 Max | Rust tree ensembles for regression, binary outcomes, right-censored survival and heterogeneous treatment effects. T |
| [`causalforest-rs`](engines/causalforest-rs) | 884.5x vs Stata, 45.6x vs R, 16.2x vs Python | Apple M4 | Generalized Random Forests (GRF), ranger forests, Stata 19 CATE/BLP/GATES/CLAN/RATE, policy trees, and Arrow IPC/Pa |
| [`conformal-rs`](engines/conformal-rs) | 299.5x vs Python | Apple M5 Max | Rust library and CLI for prediction intervals, rolling calibration and individual treatment-effect bounds. Bring he |
| [`conicopt-rs`](engines/conicopt-rs) | 23.8x vs Python | Apple M5 Max | Solve continuous linear, quadratic and conic programs from Rust. The CLI reads LP, MPS and sparse JSON models. It a |
| [`fmincon-rs`](engines/fmincon-rs) | 64.3x vs Python | Apple M5 Max | Continuous constrained optimization in Rust. The Rust core exposes a C ABI and a NumPy adapter. The CLI solves quad |
| [`globopt-rs`](engines/globopt-rs) | 28.0x vs Python | Apple M5 Max | Bounded derivative-free optimization in Rust. The solver crate depends only on Rayon. The CLI runs the same algorit |
| [`grf-rs`](engines/grf-rs) | 26.4x vs R, 48.8x vs Python | Apple M4 | Honest generalized random forests for Rust, R and Python. Estimate conditional effects, project doubly robust score |
| [`hdmlasso-rs`](engines/hdmlasso-rs) | 249.5x vs R, 184.0x vs Python | Apple M4 | Sparse regularization paths and linear post-selection inference in Rust. The library accepts canonical compressed s |
| [`hmcsmc-cuda`](engines/hmcsmc-cuda) | 21.9x vs R, 12.0x vs Python | Apple M4 | Pure Rust multi-threaded CPU equivalent of CUDA-batched Bayesian inference (ChEES-HMC, NUTS, Tempered SMC, ADVI, Pa |
| [`intlinprog-rs`](engines/intlinprog-rs) | 589.1x vs R, 5914.4x vs Python | Apple M4 | Solve sparse linear, mixed-integer linear and second-order cone minimization problems in Rust. The CLI accepts spar |
| [`mgcv-rs`](engines/mgcv-rs) | 25.9x vs Python | Apple M5 Max | Penalized generalized additive models in Rust. The library fits additive, tensor-product and graph smooths, selects |
| [`milp-rs`](engines/milp-rs) | 72069.7x vs Python | Apple M5 Max | Pure Rust branch-and-cut for bounded mixed-integer linear programs and convex quadratic objectives. The solver mini |
| [`nlpopt-rs`](engines/nlpopt-rs) | 23.1x vs Python | Apple M5 Max | Smooth nonlinear minimization in Rust with analytic derivatives. The core has no external dependencies. All methods |
| [`npkernel-cuda`](engines/npkernel-cuda) | 2306.5x vs R, 923.6x vs Python | Apple M4 | Rust library and CLI for mixed-data kernel econometrics. The default backend uses scoped CPU threads. An optional C |
| [`nuts-cuda`](engines/nuts-cuda) | 71.4x vs Python | Apple M5 Max | Zero-dependency multi-threaded Rust Dynamic HMC/NUTS, ChEES-HMC, Pathfinder variational init, reverse-mode AD for 1 |
| [`odesde-rs`](engines/odesde-rs) | 180.7x vs Python | Apple M5 Max | Pure Rust integrators for stiff ODEs, constant-mass DAEs and Itô SDEs. The numerical core uses only the Rust standa |
| [`optmodel-rs`](engines/optmodel-rs) | 345.3x vs Python | Apple M5 Max | A Rust library and command-line tool for algebraic minimization. Build objectives and constraints from indexed expr |
| [`pdslasso-rs`](engines/pdslasso-rs) | 47.6x vs Stata, 44.7x vs Python | Apple M4 | Zero-dependency multi-threaded Rust Belloni-Chernozhukov-Hansen rlasso, pdslasso/dsregress/dslogit/dspois, ivlasso/ |
| [`sparsesolve-rs`](engines/sparsesolve-rs) | 18.1x vs R, 47.9x vs Python | Apple M4 | Pure Rust direct solvers for square sparse real systems. The core uses the standard library only. CSC and CSR input |

## Deluair Ecosystem Repositories

| Repository | Scope |
| :--- | :--- |
| [`deluair-suite`](https://github.com/deluair/deluair-suite) | Unified PhD Quantitative Workbench: CLI, WebAssembly, Desktop `.dmg`, Python PyO3, Stata `.ado`, R, 32-tool MCP |
| [`deluair-causal`](https://github.com/deluair/deluair-causal) | 40 Rust Causal Inference, Panel, Survey & Microeconometrics engines |
| [`deluair-macro`](https://github.com/deluair/deluair-macro) | 30 Rust Macro, DSGE, Time Series, Trade, IO & Industrial Org engines |
| [`deluair-finance`](https://github.com/deluair/deluair-finance) | 36 Rust Quantitative Finance, Fixed Income, Derivatives, Banking & Actuarial engines |
| [`deluair-health`](https://github.com/deluair/deluair-health) | 16 Rust Health Economics, HEOR, Biostatistics & Clinical Trial engines |
| [`deluair-energy`](https://github.com/deluair/deluair-energy) | 30 Rust Power Systems, Energy Markets, Climate IAM & Spatial/Geospatial engines |
| [`deluair-ml`](https://github.com/deluair/deluair-ml) | 20 Rust Econometric ML, Bayesian HMC/NUTS, Conformal & Numerical Optimization engines |
| [`deluair-silicon`](https://github.com/deluair/deluair-silicon) | 81 Bare-Metal Apple Silicon AArch64+NEON Mach-O Kernels |
| [`hidalgo`](https://github.com/deluair/hidalgo) | Standalone Rust+PyO3 Economic Complexity Engine (ECI/PCI/proximity) |
| [`opensam`](https://github.com/deluair/opensam) | Open-Source US Regional Input-Output & Social Accounting Matrix Engine |

## License

MIT License. See [LICENSE](LICENSE).
