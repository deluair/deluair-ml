# Empirical inputs

VERIFIED 2026-12-31. SHA-256 covers the complete file including headers. Dimensions exclude the header and include the date column where present. The upstream links can change. Use the committed snapshots for reproduction.

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| [sipp1991_401k.csv](sipp1991_401k.csv) | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| [ff49_daily_2000_2026.csv.gz](ff49_daily_2000_2026.csv.gz) | 6,748 | 50 | `7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817` |

## 1991 Survey of Income and Program Participation

The staged CSV matches every column name, value and row in the [DML replication Stata file](https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta) (SHA-256 `1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2`). Compared using pandas read_stata and read_csv, exact equality ignoring storage types. This is the [401(k) study sample](https://docs.doubleml.org/stable/api/generated/doubleml.datasets.fetch_401K.html). net_tfa measures net financial assets in dollars. e401 denotes eligibility, p401 participation.

## Daily industry portfolios

[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip), SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`. The archive header identifies the October 2026 CRSP vintage. Copyright Eugene F. Fama and Kenneth R. French.

The staged extract retains the first (value-weighted) daily table from 2000-01-03 through 2026-10-30. Verified every YYYYMMDD date, industry label and return against the ZIP using exact decimal division by 100. Returns are fractions. Neither missing code (-99.99 or -999 in source units) occurs in the selected rows. Uncompressed SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`. Stored with gzip -n -9.
