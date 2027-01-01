#!/bin/sh
set -eu
python3 - << 'EOF_VERIFY'
import json, pathlib
cat = json.load(open('CATALOG.json'))
assert len(cat['engines']) > 0
for e in cat['engines']:
    p = pathlib.Path(e['path'])
    assert p.is_dir(), f'Missing engine dir: {p}'
    assert (p / 'Cargo.toml').is_file(), f'Missing Cargo.toml in {p}'
assert not pathlib.Path('.github/workflows').exists(), 'Hosted CI workflows forbidden'
assert '\u2014' not in pathlib.Path('README.md').read_text(), 'Em-dash found in README.md'
print(f"VERIFIED: {cat['repository']} ({len(cat['engines'])} Rust engines, 0 hosted CI)")
EOF_VERIFY
