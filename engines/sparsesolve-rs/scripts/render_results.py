"""Refresh just the measured tables in README from the local JSON receipt."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
receipt = json.loads((root / "benchmarks/results.json").read_text())
readme = root / "README.md"
text = readme.read_text()


def replace(name, lines):
    global text
    start, end = f"<!-- {name} -->", f"<!-- /{name} -->"
    before, tail = text.split(start)
    _, after = tail.split(end)
    text = before + "\n".join([start, *lines, end]) + after


rows = [
    "| Industry | Mean daily | Sample SD | Worst date | Return | Smoothed that day |",
    "| --- | ---: | ---: | --- | ---: | ---: |",
]
for name, f in receipt["findings"].items():
    date = str(f["min_date"])
    rows.append(
        f"| {name} | {f['mean']:.4%} | {f['sd']:.3%} | {date[:4]}-{date[4:6]}-{date[6:]} | {f['min']:.2%} | {f['fit_on_min_date']:.3%} |"
    )
replace("findings", rows)
rows = [
    f"Measured on {receipt['cpu']} ({receipt['host']}) on {receipt['utc'][:10]} UTC.",
    "",
    "| Workload | Engine | Median ms | vs Rust 1 | vs Rust 4 | Max Δx | Max residual | Δsum |",
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
]
labels = {
    "rust": "Rust",
    "rust4": "Rust ×4",
    "clang": "Clang",
    "clang4": "Clang ×4",
    "scipy": "SciPy SuperLU",
    "lapack": "SciPy LAPACK",
    "r": "R Matrix",
}
for key, title in [
    ("chains", "Chains"),
    ("numeric", "Factor + solve"),
    ("network", "Network"),
]:
    r = receipt[key]
    for engine, label in labels.items():
        if engine not in r["median_ms"]:
            continue

        def ratio(field):
            return f"{r[field][engine]:.2f}×" if engine in r.get(field, {}) else "—"

        def error(field):
            v = r[field][engine]
            return f"{v:.2e}" if v else "0"

        rows.append(
            f"| {title} | {label} | {r['median_ms'][engine]:.5f} | {ratio('speedup_vs')} | {ratio('speedup_vs_4_workers')} | {error('max_abs_diff')} | {error('max_abs_residual')} | {error('checksum_abs_diff')} |"
        )
replace("timings", rows)
readme.write_text(text)
