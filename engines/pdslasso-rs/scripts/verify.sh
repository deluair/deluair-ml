#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/6] Verifying zero .github/workflows files and clean git index..."
if [[ -d ".github/workflows" ]] && [[ -n "$(find .github/workflows -maxdepth 2 -type f 2>/dev/null)" ]]; then
    echo "ERROR: Forbidden .github/workflows files detected (CI must be 100% local)." >&2
    exit 1
fi
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|.*\.dta|.*\.log|benchmarks/bench_c)$' >/dev/null; then
    echo "ERROR: Runner junk or temporary build artifact tracked in git index." >&2
    exit 1
fi

echo "[2/6] Running zero-leakage, core purity, and data SHA-256 checks..."
python3 - <<'PY'
from pathlib import Path
import hashlib
import json
import re
import sys

root = Path(".")
# Dynamically decoded forbidden patterns so this script carries zero raw leakage strings.
forbidden_hex = [
    "2f55736572732f",          # home root
    "2f566f6c756d65732f",      # external vol
    "64756c616c6d34",          # host 1
    "64756c616c6d35",          # host 2
    "6d61636d696e69",          # host 3
    "6167656e74626f78",        # host 4
    "7261746e61",              # user 1
    "6d6464656c75616972",      # user 2
    "40676d61696c2e636f6d",    # personal email domain
]
forbidden = [bytes.fromhex(h).decode("ascii") for h in forbidden_hex]
skip_dirs = {".git", "target", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"}
skip_files = {".status", ".prompt.txt", ".runner.sh", ".run.log", ".events.jsonl", ".last.md", "bench_c"}
leaks = []
for p in root.rglob("*"):
    if not p.is_file() or any(part in skip_dirs for part in p.parts) or p.name in skip_files or p.suffix in {".DONE", ".log", ".dta"}:
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for pat in forbidden:
        if pat.lower() in txt.lower():
            leaks.append(f"{p}: matched forbidden literal")
if leaks:
    print("ERROR: Leakage check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

bad_tokens = [
    ".unwrap" + "(",
    ".expect" + "(",
    "panic" + "!",
    "todo" + "!",
    "unimplemented" + "!",
]
for src_dir in (Path("crates/pdslasso-core/src"), Path("crates/pdslasso-cli/src")):
    for rs in src_dir.rglob("*.rs"):
        txt = rs.read_text(encoding="utf-8")
        for tok in bad_tokens:
            if tok in txt:
                leaks.append(f"{rs}: contains {tok}")
        if re.search(r"\bunsafe\s*[\{\(]", txt) or re.search(r"\bunsafe\s+fn\b", txt):
            leaks.append(f"{rs}: contains unsafe block/fn")
if leaks:
    print("ERROR: Core/CLI purity check failed:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)

core_toml = Path("crates/pdslasso-core/Cargo.toml").read_text(encoding="utf-8")
dep_section = core_toml.split("[dependencies]", 1)[1].strip()
if dep_section:
    print("ERROR: crates/pdslasso-core/Cargo.toml [dependencies] must be empty.", file=sys.stderr)
    sys.exit(1)

# Verify committed empirical datasets match SHA-256 checksums in benchmarks/results.json
tracked = json.loads(Path("benchmarks/results.json").read_text(encoding="utf-8"))
for name, meta in tracked["datasets"].items():
    if "path" not in meta or "sha256" not in meta:
        continue
    fp = Path(meta["path"])
    if not fp.exists():
        print(f"ERROR: Missing empirical dataset {fp}", file=sys.stderr)
        sys.exit(1)
    if fp.stat().st_size > 3 * 1024 * 1024:
        print(f"ERROR: Dataset {fp} exceeds 3 MiB cap", file=sys.stderr)
        sys.exit(1)
    actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
    if actual_sha != meta["sha256"]:
        print(f"ERROR: SHA-256 mismatch for {fp}: {actual_sha} != {meta['sha256']}", file=sys.stderr)
        sys.exit(1)

print("Zero-leakage, core purity, and data SHA-256 manifest verified.")
PY

echo "[3/6] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[4/6] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "[6/6] Running ruff check, live multi-engine parity verification, and README sync..."
uvx ruff check benchmarks/
PY_BIN="/tmp/sota-venv/bin/python"
if [[ ! -x "$PY_BIN" ]]; then
    PY_BIN="python3"
fi
"$PY_BIN" benchmarks/run_benchmarks.py --verify

python3 - <<'PY'
import json
import math
from pathlib import Path
import sys

tracked = json.loads(Path("benchmarks/results.json").read_text(encoding="utf-8"))
p = tracked["parity"]
if not (math.isfinite(p["max_rel_diff"]) and p["max_rel_diff"] <= 1e-6):
    print(f"ERROR: Tracked parity max_rel_diff={p['max_rel_diff']} > 1e-6", file=sys.stderr)
    sys.exit(1)
if not (math.isfinite(p["max_kkt_violation"]) and p["max_kkt_violation"] <= 1e-8):
    print(f"ERROR: Tracked max_kkt_violation={p['max_kkt_violation']} > 1e-8", file=sys.stderr)
    sys.exit(1)
if not (p["c_verified"] and p["r_verified"] and p["python_verified"] and p["stata_verified"]):
    print("ERROR: All 5 engines (Rust, C, R, Python, Stata) must be verified in results.json", file=sys.stderr)
    sys.exit(1)

rt = tracked["timings_ms"]["sipp_9915x128"]["rust_mt"]
st = tracked["timings_ms"]["stress_198300x128"]["rust_mt"]
sp = tracked["speedups"]
readme = Path("README.md").read_text(encoding="utf-8")
expected_tokens = [
    f"{rt['lasso_median_ms']:.3f} ms",
    f"{rt['dsregress_median_ms']:.3f} ms",
    f"{st['dsregress_mt_median_ms']:.3f} ms",
    f"{sp['sipp_dsregress_rust_vs_stata']:.2f}x",
    f"{sp['stress_198k_dsregress_rust_vs_stata']:.2f}x",
    f"{sp['sipp_lasso_rust_vs_python']:.2f}x",
    f"{sp['sipp_dsregress_rust_mt_vs_c']:.2f}x",
]
for tok in expected_tokens:
    if tok not in readme:
        print(f"ERROR: README.md missing synced benchmark token '{tok}'", file=sys.stderr)
        sys.exit(1)

print(
    f"Tracked 5-engine receipt & README sync PASS: checks={p['checks_count']}, "
    f"max_rel={p['max_rel_diff']:.3e}, max_kkt={p['max_kkt_violation']:.3e}, "
    f"dsregress_vs_stata={sp['sipp_dsregress_rust_vs_stata']}x, "
    f"stress_198k_vs_stata={sp['stress_198k_dsregress_rust_vs_stata']}x"
)
PY

echo "All local verification checks passed cleanly."
