# Daily industry portfolio returns

VERIFIED 2026-12-31 against the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [49 Industry Portfolios, daily CSV archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip). The archive header identifies the October 2026 CRSP database. The download URL rolls forward. The hashes identify this specific vintage.

The staged file contains 6,748 trading dates from 2000-01-03 through 2026-10-30 and 50 columns (date plus 49 industry returns in decimal units). Every date, industry label and decimal return multiplied by 100 matched the archive's daily value-weighted section exactly using decimal arithmetic. Neither missing sentinel (-99.99 or -999) occurred in this slice.

`ff49.csv.gz` contains 330,603 rows (49 × 6,747) and four columns in original industry order then ascending date. `industry` is the source label, `date` is YYYYMMDD, `ret` is daily return in percent and `lag` is the same industry's previous trading day return in percent. The first response date is 2000-01-04. The first trading date supplies only the initial lag. No imputation, holidays, repeated panels or generated observations.

| File | SHA-256 |
|---|---|
| Source ZIP | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| 49_Industry_Portfolios_Daily.csv | `f799b441c3ebc079efe6446ed32cd786647af8d7452a226171d230ac9192cfda` |
| Staged ff49_daily_2000_2026.csv | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| ff49.csv.gz | `aadf4da7789d6fde7fd73f05caa22bd492f4daa0ab934dc2ae78af36b829f2e1` |
| Decompressed ff49.csv | `7de960334d9787934b02ea544d4b6a353fffccf295196aca6c6dc9ca3df8db6d` |
