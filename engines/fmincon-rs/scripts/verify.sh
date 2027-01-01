#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print | grep -q .; then
    echo "Hosted workflow found" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.prompt\.txt|\.events\.jsonl|\.last\.md|\.status|\.runner\.sh|\.run\.log|.*\.DONE|.*\.log$|.*\.dta$|target/|__pycache__/|\.github/workflows/.*\.ya?ml$)'; then
    echo "Forbidden tracked file" >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export C_BENCH_FLAGS="-O3 -mcpu=native"
if [[ "$(uname -m)" == x86_64 ]]; then
    export C_BENCH_FLAGS="-O3 -march=native"
fi
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --release
cargo build --locked --release
clang $C_BENCH_FLAGS -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
clang -Wall -Wextra -Werror -Ibindings -x c - -Ltarget/release -lfmincon_core -Wl,-rpath,"$PWD/target/release" -o target/c-api <<'C'
#include "fmincon.h"
#include <math.h>
int main(void) {
    double x = 0, lower = 0, upper = 1, h = 2, g = -4;
    fm_problem problem = {.n=1, .method=FM_ACTIVE, .x=&x, .lower=&lower, .upper=&upper,
                          .matrix=&h, .vector=&g, .max_iter=100, .tol=1e-9};
    fm_report report;
    if (fm_solve(&problem, &report) != FM_OK) return 1;
    return !(fabs(x-1) < 1e-9 && fabs(report.value+3) < 1e-9);
}
C
target/c-api
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python" ]]; then python=python3; fi
unset PYTHONOPTIMIZE FMINCON_LIB
"$python" benchmarks/check.py "$@"
