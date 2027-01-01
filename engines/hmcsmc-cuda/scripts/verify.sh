#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/6] Checking zero hosted CI workflows..."
if [ -d ".github/workflows" ] && [ -n "$(ls -A .github/workflows 2>/dev/null || true)" ]; then
  echo "ERROR: .github/workflows must not exist in local-CI repo" >&2
  exit 1
fi
if [ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]; then
  "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/6] Running zero-leakage and library purity checks..."
python3 - <<'PY'
import pathlib
import re
import sys
import subprocess

root = pathlib.Path(".").resolve()
forbidden = [
    "/" + "Us" + "ers/",
    "/" + "Vol" + "umes/",
    "dul" + "alm4",
    "dul" + "alm5",
    "mac" + "mini",
    "agent" + "box",
    "rat" + "na",
    "mddeluair" + "hossen",
]
email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
def listed(*opts):
    raw = subprocess.check_output(["git","ls-files","-z",*opts])
    return [pathlib.Path(p.decode()) for p in raw.split(b"\0") if p]

junk = {".status",".prompt.txt",".runner.sh",".run.log",".events.jsonl",".last.md"}
for path in listed():
    if (path.name in junk or path.suffix in {".DONE",".dta",".log"} or
            {"target","__pycache__"}.intersection(path.parts)):
        sys.exit(f"Tracked runner or build artifact: {path}")
    if path.parts[:2] == (".github","workflows"):
        sys.exit(f"Hosted CI workflow: {path}")
for relative in listed("--cached","--others","--exclude-standard"):
    path = root / relative
    if path.is_file() and path.stat().st_size > 3_000_000:
        sys.exit(f"File exceeds size limit: {relative}")
    if not path.is_file():
        continue
    if path.name in {"c_ref"} or path.suffix in {".png", ".jpg", ".bin", ".o"}:
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    rel = path.relative_to(root).as_posix()
    for pat in forbidden:
        if pat in text:
            print(f"LEAKAGE ERROR: found forbidden pattern in {rel}", file=sys.stderr)
            sys.exit(1)
    for m in email_re.finditer(text):
        addr = m.group(0)
        if not addr.endswith("users.noreply.github.com"):
            print(f"LEAKAGE ERROR: unexpected email {addr} in {rel}", file=sys.stderr)
            sys.exit(1)

core_src = root / "crates" / "hmcsmc-core" / "src"
bad_tokens = [
    ".un" + "wrap(",
    ".ex" + "pect(",
    "pan" + "ic!(",
    "to" + "do!(",
    "unimple" + "mented!(",
    "unsa" + "fe",
]
for rs in core_src.rglob("*.rs"):
    content = rs.read_text(encoding="utf-8")
    for tok in bad_tokens:
        if tok == "unsa" + "fe" and rs.name == "lib.rs":
            cleaned = content.replace("#![forbid(unsafe_code)]", "")
            if tok in cleaned:
                print(f"PURITY ERROR: '{tok}' found in {rs}", file=sys.stderr)
                sys.exit(1)
        elif tok in content:
            print(f"PURITY ERROR: '{tok}' found in {rs}", file=sys.stderr)
            sys.exit(1)
PY

echo "[3/6] Checking Rust formatting (cargo fmt)..."
cargo fmt --all -- --check

echo "[4/6] Running Rust clippy (-D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[5/6] Running Rust release tests..."
cargo test --workspace --release --locked

echo "[6/6] Running Python lint, benchmarks (--check), and parity assertions..."
if command -v ruff >/dev/null; then
  ruff check --no-cache benchmarks/ metal/
else
  uvx ruff check --no-cache benchmarks/ metal/
fi
PYTHON="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi
"$PYTHON" benchmarks/run_benchmarks.py --check
"$PYTHON" benchmarks/tables.py --check
echo "All verification gates PASSED."
