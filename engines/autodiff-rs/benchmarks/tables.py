"""Keep the recorded tables reproducible without rewriting measurements on verify."""
import json
import sys
from pathlib import Path

report = json.loads(Path("benchmarks/results.json").read_text())
engines = report["engines"]
rust = engines["Rust"]
series = dict(zip(rust["columns"], rust["values"], strict=True))
rows = [f'On {report["cpu"]}, each sample processed {report["observations"]:,} returns. '
        'The speedup column divides each median by the Rust median.', '',
        '| Engine | Median ms | Rust speedup | Max absolute error | Max checksum error |',
        '|---|---:|---:|---:|---:|']
for name, e in engines.items():
    rows.append(f'| {name} | {e["median_ms"]:.6f} | {e["rust_speedup"]:.2f}× | '
                f'{e["max_abs_error"]:.3g} | {e["checksum_max_abs_error"]:.3g} |')
rows += ['', 'The checksum averages each of the five outputs across industries. '
         'Errors use Rust as the reference. The full comparison covers all 245 outputs.', '',
         '| Series | Mean loss | ∂ω | ∂α | ∂γ | ∂β |', '|---|---:|---:|---:|---:|---:|']
for name in ['Food', 'Banks', 'Gold', 'Coal', 'All 49']:
    values = rust["checksum"] if name == 'All 49' else series[name]
    rows.append(f'| {name} | ' + ' | '.join(f'{x:.8f}' for x in values) + ' |')
audit = report["audit"]
rows += ['', f'The largest absolute difference from the separate reverse sweep was '
         f'{audit["reverse_max_abs_error"]:.3g}. The Hessian-vector check against NumPy '
         f'complex-step differentiation differed by at most {audit["hvp_complex_step_max_abs_error"]:.3g}.',
         '', 'For the Banks log-variance path, the full CSR checks gave the following results.', '',
         '| Matrix | Structural entries | Colors | Max absolute error |', '|---|---:|---:|---:|']
for key, m in report["banks_sparse"].items():
    rows.append(f'| {key.title()} | {m["nnz"]:,} | {m["colors"]} | {m["max_abs_error"]:.3g} |')
fit = report["regression"]["banks"]
rows += ['', 'A separate OLS regression of daily Banks returns on Insur and Fin '
         f'used {fit["n"]:,} complete days and had rank {fit["rank"]}.', '',
         '| Term | Coefficient | HC3 standard error |', '|---|---:|---:|']
for x, b, se in zip(["Intercept", *fit["predictors"]], fit["coefficients"], fit["se"], strict=True):
    rows.append(f'| {x} | {b:.8f} | {se:.8f} |')
path = Path("README.md")
start, end = "<!-- results -->", "<!-- /results -->"
before, block = path.read_text().split(start)
_, after = block.split(end)
text = before + start + "\n\n" + "\n".join(rows) + "\n\n" + end + after
if "--record" in sys.argv:
    path.write_text(text)
elif text != path.read_text():
    raise ValueError("README tables disagree with benchmarks/results.json")
