#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if compgen -G '.github/workflows/*.yml' >/dev/null || compgen -G '.github/workflows/*.yaml' >/dev/null; then
    echo "Hosted workflows are forbidden" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.DONE|.*\.log|.*\.dta|target/.*|__pycache__/.*)$'; then
    echo "Tracked runner or build artifacts" >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export CFLAGS="-std=c11 -O3 -mcpu=native -pthread -Wall -Wextra -Werror"
if [[ "$(uname -m)" != arm64 && "$(uname -m)" != aarch64 ]]; then
    CFLAGS="${CFLAGS/-mcpu=native/-march=native}"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --release --workspace
cargo build --locked --release --workspace
clang $CFLAGS benchmarks/reference.c -lm -o target/reference
if [[ -n "${PYTHON:-}" ]]; then
    "$PYTHON" benchmarks/check.py
elif [[ -x /tmp/sota-venv/bin/python ]]; then
    /tmp/sota-venv/bin/python benchmarks/check.py
elif python3 -c 'import scipy.sparse.linalg' 2>/dev/null; then
    python3 benchmarks/check.py
else
    uv run --with scipy python benchmarks/check.py
fi
