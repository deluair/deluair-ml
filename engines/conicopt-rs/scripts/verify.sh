#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print -quit | grep -q .; then
    echo "Hosted workflow detected" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|.*\.log|.*\.dta|target/.*|__pycache__/.*)$'; then
    echo "Tracked runner artifact" >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cargo fmt --all --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --release --locked
cargo build --locked --release --bins
case "$(uname -m)" in
    arm64|aarch64) cpu=-mcpu=native ;;
    *) cpu=-march=native ;;
esac
export CLANG_FLAGS="-std=c11 -Wall -Wextra -Werror -O3 $cpu -ffp-contract=off -pthread"
clang $CLANG_FLAGS benchmarks/reference.c -lm -o target/reference
if [[ -x /tmp/sota-venv/bin/python ]]; then
    /tmp/sota-venv/bin/python benchmarks/check.py "$@"
else
    python3 benchmarks/check.py "$@"
fi
