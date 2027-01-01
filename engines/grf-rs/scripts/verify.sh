#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export R_LIBS="$PWD/target/rlib${R_LIBS:+:$R_LIBS}"
python=${PYTHON:-/tmp/sota-venv/bin/python}
if [[ ! -x "$python" ]]; then python=python3; fi
export CFLAGS="-O3 -mcpu=native -ffp-contract=off"
if [[ $(uname -m) == x86_64 ]]; then export CFLAGS="-O3 -march=native -ffp-contract=off"; fi
if [[ -x target/r/bin/Rscript ]]; then export PATH="$PATH:$PWD/target/r/bin"; fi
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -name '*.yml' -o -name '*.yaml' \) -print -quit | grep -q .; then
    echo "hosted workflows prohibited" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|.*\.log|.*\.dta|target/.*|__pycache__/.*)$'; then
    echo "runner artifacts tracked" >&2
    exit 1
fi
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked
scripts/build-r.sh
Rscript --vanilla benchmarks/check.R
# Split these compiler options into separate arguments.
read -ra flags <<<"$CFLAGS"
clang "${flags[@]}" -shared -fPIC benchmarks/reference.c -o target/reference.so
"$python" benchmarks/check.py
