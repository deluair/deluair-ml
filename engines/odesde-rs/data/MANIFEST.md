# Daily industry returns

**VERIFIED 2026-12-31** against the first (value-weighted, including dividends) daily table of Kenneth R. French's [49 Industry Portfolios, Daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The [publisher ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip) rolls forward. Its archived CSV header identifies the 202610 CRSP database.

[ff49_daily_2000_2026.csv](ff49_daily_2000_2026.csv) contains 6,748 observations from 2000-01-03 through 2026-10-30, inclusive. The 50 columns are the trading date (YYYYMMDD) and 49 returns in decimal units. There are 330,652 observed returns and no missing cells. Exclude the equal-weighted table. Read all value-weighted rows from 2000 onward, divide the percent entries by 100, name the first column date and retain the industry labels in source order. Neither source missing code (-99.99 or -999) occurs in the window.

All dates, headers and returns in the staged file were compared against the archived CSV using decimal arithmetic. The committed CSV strips trailing fractional zeros and trailing decimal points, with LF line endings. No observation was imputed or duplicated.

| File | SHA-256 |
|---|---|
| Original ZIP (local archive ws-49.zip) | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| 49_Industry_Portfolios_Daily.csv inside ZIP | `f799b441c3ebc079efe6446ed32cd786647af8d7452a226171d230ac9192cfda` |
| Staged /tmp/sota-data/ff49_daily_2000_2026.csv | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| Committed ff49_daily_2000_2026.csv | `3f891229ebf4511f023b0f7610aa91f357a40b7650c0b67d4481cd2c3e9dd539` |
