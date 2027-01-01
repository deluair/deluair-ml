# Daily industry returns

**VERIFIED 2026-12-31.** Kenneth R. French Data Library, [49 Industry Portfolios, daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). The [source ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip) identifies the 202610 CRSP vintage. The library revises history, so the live ZIP may change.

The committed extract is the **Average Value Weighted Returns – Daily** block of `49_Industry_Portfolios_Daily.csv` from 2000-01-03 through 2026-10-30 inclusive. Both CSV extracts have 6,748 data rows and 50 columns. The first column is the trading date (YYYYMMDD). The remaining 49 columns are simple daily returns in decimal units, in the original industry order. No days were imputed. The final year is partial.

| File | SHA-256 |
| --- | --- |
| Upstream `49_Industry_Portfolios_Daily_CSV.zip` | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged `ff49_daily_2000_2026.csv` | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| [ff49.csv](ff49.csv) | `3084c5fdceeb16c0f46186f32bcf0da7a391e52ccd288bf0f3620421e126ead3` |

I compared all dates, industry labels and 330,652 staged returns to the source block using decimal arithmetic and dividing the source percentages by 100. All matched. Neither source missing code (−99.99 or −999) occurs in this span. Reformatting the staged return fields from eight to four decimal places with LF line endings preserved every value. The source data retain their original attribution and rights.
