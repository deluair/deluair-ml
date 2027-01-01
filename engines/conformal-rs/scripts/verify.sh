#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -iname '*.yml' -o -iname '*.yaml' \) -print -quit | grep -q .; then
    echo 'Hosted workflows are forbidden' >&2
    exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    tracked=$(git ls-files)
    if grep -Ei '(^|/)(target|__pycache__)/|\.(log|dta)$|(^|/)(\.prompt\.txt|\.events\.jsonl|\.last\.md|\.status|\.runner\.sh|\.run\.log|[^/]*\.DONE)$|^\.github/workflows/.*\.ya?ml$' <<<"$tracked"; then
        echo 'Tracked runner artifacts or workflows' >&2
        exit 1
    fi
fi
export RUSTFLAGS="-C target-cpu=native"
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo build --locked --workspace --release
cargo test --locked --workspace --release
case "$(uname -m)" in
    arm64|aarch64) native=-mcpu=native ;;
    *) native=-march=native ;;
esac
export BENCH_CFLAGS="-O3 $native -ffp-contract=off -pthread -Wall -Wextra -Werror"
clang $BENCH_CFLAGS benchmarks/reference.c -lm -o target/reference
if [[ -x /tmp/sota-venv/bin/python ]]; then
    /tmp/sota-venv/bin/python benchmarks/check.py "$@"
else
    uv run --script benchmarks/check.py "$@"
fi
