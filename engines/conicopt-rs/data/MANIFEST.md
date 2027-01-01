# Daily industry returns

VERIFIED 2026-12-31 UTC against the October 2026 CRSP vintage of Kenneth R. French’s [49 Industry Portfolios, Daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) ([CSV archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip)). The upstream link rolls forward. The checksums identify the snapshot used here.

| File | SHA-256 |
|---|---|
| Source ZIP containing `49_Industry_Portfolios_Daily.csv` | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged `/tmp/sota-data/ff49_daily_2000_2026.csv`, also the decompressed CSV | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| Committed `ff49_daily_2000_2026.csv.gz` | `7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817` |

The first table, “Average Value Weighted Returns -- Daily”, contains returns in percent. The extract starts at 2000-01-03 and ends at 2026-10-30 inclusive. It contains 6,748 distinct dates in ascending order and 50 columns including the YYYYMMDD date. All 49 industry labels, dates and 330,652 decimal returns matched the archive after exact decimal division by 100. Neither source missing code (-99.99 or -999) occurs in this interval. The staged CSV was compressed with `gzip -n -9` without reformatting.
