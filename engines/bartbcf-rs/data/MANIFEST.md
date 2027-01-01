# Empirical inputs

VERIFIED 2026-12-31 against the linked archives. Counts exclude headers. Digests are SHA-256 of file bytes.

| File | Rows | Columns | Digest |
|---|---:|---:|---|
| sipp1991_401k.csv | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| ff49_daily_2000_2026.csv.gz | 6,748 | 50 | `b49ece100f727e68ee07029f38b2f64ea13e00c22c0b0a2ea870cb7afeb3b7ca` |

## 1991 Survey of Income and Program Participation

The staged CSV matches the [DML replication extract](https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta) cell for cell, including row order and column names (pandas read_stata and read_csv). Stata SHA-256 `1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2`. See the [DoubleML dataset notes and references](https://docs.doubleml.org/stable/api/generated/doubleml.datasets.fetch_401K.html). The Stata variable labels identify e401 as eligibility, p401 as participation and net_tfa as net total financial assets. No survey weights are supplied. The CSV is unchanged.

## Daily industry returns

Kenneth R. French Data Library, [49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily CSV archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip), CRSP 202610. ZIP SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`. The staged CSV contains dates from 2000-01-03 through 2026-10-30 and 49 value-weighted daily portfolio returns as fractions. Compared every date and industry header, and each decimal return multiplied by 100 against the archive's first (value-weighted) table. No missing codes in this window. Gzip with mtime zero preserves CSV bytes, SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` after decompression.

The benchmark stacks industry-days after constructing within-industry lags. Source data retain their respective providers' terms.
