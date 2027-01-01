#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print | grep -q .; then
  echo "Hosted workflows prohibited" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|.*\.log|.*\.dta|target/.*|__pycache__/.*)$'; then
  exit 1
fi
export CARGO_TARGET_DIR="$PWD/target"
export RUSTFLAGS="-C target-cpu=native"
case "$(uname -m)" in
  arm64|aarch64) cpu=-mcpu=native ;;
  *) cpu=-march=native ;;
esac
export BENCH_CFLAGS="-O3 $cpu -ffp-contract=off"
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked
clang -O3 "$cpu" -ffp-contract=off -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
if [[ -n "${PYTHON:-}" ]]; then
  "$PYTHON" benchmarks/check.py "$@"
elif [[ -x /tmp/sota-venv/bin/python ]]; then
  /tmp/sota-venv/bin/python benchmarks/check.py "$@"
elif python3 -c 'import scipy, sklearn, statsmodels' 2>/dev/null; then
  python3 benchmarks/check.py "$@"
else
  uv run --no-project --with scipy --with scikit-learn --with statsmodels python benchmarks/check.py "$@"
fi
