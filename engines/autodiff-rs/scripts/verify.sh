#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$PWD/target"
export RUSTFLAGS="-C target-cpu=native"
case "$(uname -m)" in
    arm64|aarch64) export C_FLAGS="-O3 -mcpu=native" ;;
    *) export C_FLAGS="-O3 -march=native" ;;
esac
python=${PYTHON:-/tmp/sota-venv/bin/python}
if [[ ! -x "$python" ]]; then python=python3; fi
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -iname '*.yml' -o -iname '*.yaml' \) -print)" ]]; then
    echo 'Hosted workflows are forbidden' >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.prompt\.txt|\.events\.jsonl|\.last\.md|\.status|\.runner\.sh|\.run\.log|[^/]*\.DONE|target|__pycache__|[^/]*\.(log|dta))(/|$)|^\.github/workflows/.*\.ya?ml$'; then
    echo 'Tracked runner, build or CI artifacts' >&2
    exit 1
fi
cargo fmt --all -- --check
rustfmt --edition 2024 --check examples/*.rs
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --locked --release
cargo build --locked --release
./scripts/solvers.sh
clang $C_FLAGS -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
"$python" benchmarks/check.py "$@"
"$python" benchmarks/tables.py "$@"
