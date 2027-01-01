"""Verify the committed FF49 extract against the publisher's pinned zip."""

import csv
import hashlib
import io
import sys
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

archive = Path(sys.argv[1])
expected = "40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353"
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
    raise ValueError("expected the October 2026 archive in data/MANIFEST.md")
data = Path(__file__).resolve().parents[1] / "data/ff49.csv"
with ZipFile(archive) as z, data.open() as f:
    source = io.TextIOWrapper(
        z.open("49_Industry_Portfolios_Daily.csv"), encoding="latin1"
    )
    for line in source:
        if line.strip() == "Average Value Weighted Returns -- Daily":
            break
    raw, rows = csv.reader(source), csv.reader(f)
    if next(raw)[1:] != next(rows)[1:]:
        raise ValueError("industry names differ")
    count = 0
    for record in raw:
        if not record:
            break
        if record[0] < "20000103":
            continue
        date, *returns = next(rows)
        if date != record[0] or [Decimal(v) * 100 for v in returns] != list(
            map(Decimal, record[1:])
        ):
            raise ValueError(f"return mismatch at {date}")
        count += 1
    if count != 6748 or next(rows, None) is not None:
        raise ValueError("row count differs")
    print(f"Verified {count} daily rows against the value-weighted panel")
