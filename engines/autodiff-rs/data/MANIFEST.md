# Daily industry returns

The committed file is a lossless gzip copy of the staged public extract
`/tmp/sota-data/ff49_daily_2000_2026.csv`, made with `gzip -9n -c`.
Its source is Kenneth R. French's [49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html),
[Daily CSV archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip),
**202610 CRSP** vintage. The upstream URL rolls forward. Source data copyright
Eugene F. Fama and Kenneth R. French. The MIT license covers the software.

Use the first section (Average Value Weighted Returns, Daily), dates 20000103
through 20261030 inclusive. Preserve industry order, name the date column
`date`, divide percent returns by 100 and print eight decimal places.
There are 6,748 rows excluding the header, 50 columns including YYYYMMDD,
330,652 returns and no missing codes (-99.99 or -999 in source units).
Compared with the downloaded vintage, all names and dates matched and
the largest binary64 difference after unit conversion was 2.78e-17.

| Object | SHA-256 |
|---|---|
| Upstream ZIP checked 2026-12-31 | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| ff49_daily_2000_2026.csv | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| ff49_daily_2000_2026.csv.gz | `7669d89f280866be3adf11494b3d513ef830010a17d441eb26cf6433fa458817` |
