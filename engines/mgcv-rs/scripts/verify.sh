#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv-cache}"
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C target-cpu=native"
check_local_only() {
    if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print)" ]]; then
        echo "Hosted workflows are forbidden" >&2
        exit 1
    fi
    if git ls-files | grep -E '(^|/)(\.status$|\.prompt\.txt$|\.runner\.sh$|\.events\.jsonl$|\.last\.md$|[^/]*\.(DONE|log|dta)$|target/|__pycache__/|\.github/workflows/.*\.ya?ml$)'; then
        echo "Tracked runner, build or workflow artifact" >&2
        exit 1
    fi
    for artifact in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md mgcv-rs.SOTA2.DONE target/check __pycache__/check tmp.log tmp.dta; do
        git check-ignore -q "$artifact" || { echo "Missing ignore rule for $artifact" >&2; exit 1; }
    done
}
check_local_only
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
if [[ -x /tmp/sota-venv/bin/python ]]; then
    /tmp/sota-venv/bin/python benchmarks/check.py
elif python3 -c 'from datetime import UTC; import scipy, sklearn, statsmodels' 2>/dev/null; then
    python3 benchmarks/check.py
else
    uv run --no-project --with scipy --with scikit-learn --with statsmodels python benchmarks/check.py
fi
git diff --check
git diff --cached --check
check_local_only
