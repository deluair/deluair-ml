#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )) || [[ -n $(git ls-files -- '.github/workflows/*.yml' '.github/workflows/*.yaml') ]]; then
    echo "Hosted workflows are forbidden" >&2
    exit 1
fi
if [[ -n $(git ls-files -- '.status' '.prompt.txt' '.runner.sh' '.run.log' '.events.jsonl' '.last.md' '*.DONE' 'target/*' '*/target/*' '__pycache__/*' '*/__pycache__/*' '*.log' '*.dta') ]]; then
    echo "Tracked runner or build output" >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
git ls-files -z | while IFS= read -r -d '' file; do
    if [[ -f "$file" && $(wc -c < "$file") -gt 3000000 ]]; then
        echo "Oversized tracked file: $file" >&2
        exit 1
    fi
done
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --workspace --release --locked
cargo test --workspace --release --locked
for method in bdf radau esdirk ros2; do
    target/release/odesde-cli "$method" 4 1e-7
    target/release/odesde-cli "$method" 4 1e-7 qr
done
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv}"
python_bin="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
if "$python_bin" -c "import numpy, scipy, datetime; assert hasattr(datetime, 'UTC')" 2>/dev/null; then
    "$python_bin" benchmarks/check.py
else
    uv run --no-project --python '>=3.11' --with numpy --with scipy python benchmarks/check.py
fi
git diff --check
git diff --cached --check
