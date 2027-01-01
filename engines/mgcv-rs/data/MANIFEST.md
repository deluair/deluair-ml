# 49 industry portfolios

VERIFIED 2026-12-31 against Kenneth R. French's [portfolio definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html) and the local copy of the [daily archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip). The archive is updated over time. Its header identifies the 202610 CRSP database.

`ff49.csv` contains 6,748 trading dates from 2000-01-03 through 2026-10-30 inclusive. The 50 fields are YYYYMMDD and 49 **value-weighted** daily portfolio returns in source order. Each is a decimal fraction (0.01 means 1%). Data attribution belongs to Eugene F. Fama and Kenneth R. French.

Compared every date, industry name and return in the staged extract against the first table of `49_Industry_Portfolios_Daily.csv` using exact decimal arithmetic. All 330,652 returns equal the source percentages divided by 100. Neither source missing code (−99.99, −999) occurs in this interval. The committed copy removes four trailing decimal zeros and uses UTF-8 with LF line endings. No interpolation, row duplication or price reconstruction.

| File | SHA-256 |
|---|---|
| Source ZIP | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged `ff49_daily_2000_2026.csv` | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| Committed `ff49.csv` | `3084c5fdceeb16c0f46186f32bcf0da7a391e52ccd288bf0f3620421e126ead3` |
