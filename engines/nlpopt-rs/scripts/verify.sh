#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status$|\.prompt\.txt$|\.runner\.sh$|\.events\.jsonl$|\.last\.md$|.*\.(DONE|log|dta)$|target/|__pycache__/)'; then
  echo "Runner or build artifacts tracked" >&2
  exit 1
fi
for item in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md x.DONE target/x __pycache__/x x.log x.dta; do
  git check-ignore --quiet --no-index "$item"
done
git diff --check
git diff --cached --check
export RUSTFLAGS="-C target-cpu=native"
cargo fmt --check
cargo clippy --release --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --workspace
# Standalone rustdoc needs native objects even when release emits LTO bitcode.
cargo build --locked -p nlpopt-core
rustdoc --edition 2021 --test README.md --extern nlpopt_core=target/debug/libnlpopt_core.rlib
case "$(uname -m)" in
  arm64|aarch64) cpu=-mcpu=native ;;
  *) cpu=-march=native ;;
esac
export NLP_CFLAGS="-O3 $cpu -ffp-contract=off"
clang -Wall -Wextra -Werror -O3 "$cpu" -ffp-contract=off benchmarks/reference.c -lm -o target/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONOPTIMIZE
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
if [[ -z "${NLP_PYTHON:-}" && -x /tmp/sota-venv/bin/python ]]; then
  NLP_PYTHON=/tmp/sota-venv/bin/python
fi
if [[ -n "${NLP_PYTHON:-}" ]]; then
  uv run --no-project --python "$NLP_PYTHON" python benchmarks/check.py
else
  uv run --no-project --python 3.12 --with 'scipy>=1.14' --with numpy --with pandas --with statsmodels python benchmarks/check.py
fi
