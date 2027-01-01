# Daily industry portfolio returns

[Ken French Data Library, 49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html).
The [daily CSV zip](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip)
contained `49_Industry_Portfolios_Daily.csv` from the **202610 CRSP database**.
This is the first panel, “Average Value Weighted Returns -- Daily”.
The download URL tracks new releases. Hashes identify this particular snapshot.

| File | SHA-256 |
| --- | --- |
| Publisher zip, checked 2026-12-31 | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged `/tmp/sota-data/ff49_daily_2000_2026.csv` | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| Committed [ff49.csv](ff49.csv) | `3f891229ebf4511f023b0f7610aa91f357a40b7650c0b67d4481cd2c3e9dd539` |

Both extracts have 6,748 rows excluding the header and 50 columns.
The first column is a YYYYMMDD trading date from 20000103 to 20261030.
The next 49 columns are simple daily returns in decimal units, preserving
the publisher's industry names and order. All 330,652 cells are observed.
No missing sentinels, interpolation, clipping or rounding were needed.

The committed CSV removes trailing fractional zeros and trailing decimal
points from the staged return strings and uses LF line endings.
Every label, date and decimal return was checked against the corresponding
archive row after dividing its percentage by 100. To repeat that comparison
with the pinned archive, run `python3 scripts/check_archive.py /path/to/archive.zip`.
Local verification only needs the committed extract and pins its digest.

Data attribution belongs to the original providers. The repository's software
license applies to code.
