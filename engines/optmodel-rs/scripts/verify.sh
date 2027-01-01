#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" ]]; then
  PYTHON=python3
  if [[ -x /tmp/sota-venv/bin/python ]]; then PYTHON=/tmp/sota-venv/bin/python; fi
fi
export CARGO_TARGET_DIR="$PWD/target"
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
  echo "Hosted workflows are prohibited" >&2
  exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.events\.jsonl|\.last\.md|.*\.(DONE|log|dta))$|(^|/)(target|__pycache__)/|^\.github/workflows/.*\.ya?ml$'; then
    exit 1
  fi
fi
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
case "$(uname -m)" in
  arm64|aarch64) export CLANG_CPU=-mcpu=native ;;
  *) export CLANG_CPU=-march=native ;;
esac
clang -std=c11 -O3 "$CLANG_CPU" -Wall -Wextra -Werror -pthread benchmarks/reference.c -lm -o target/reference
"$PYTHON" benchmarks/check.py
