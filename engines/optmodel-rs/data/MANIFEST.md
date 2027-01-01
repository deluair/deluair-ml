# Daily industry returns

VERIFIED 2026-12-31 against the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip). The archive identifies its CRSP database vintage as 202610. The download URL rolls forward.

`ff49_daily_2000_2026.csv.gz` contains the exact bytes of the staged `/tmp/sota-data/ff49_daily_2000_2026.csv` after decompression. It has 6,748 data rows and 50 columns, a YYYYMMDD date and 49 industry returns in decimal units. Dates increase strictly from 20000103 through 20261030. No missing observations.

For replication, select the first block (Average Value Weighted Returns, Daily) of `49_Industry_Portfolios_Daily.csv` in the ZIP. Restrict to the inclusive dates above, name the first column `date`, preserve industry labels and order, divide percentage values by 100 and print eight decimal places. The source missing codes −99.99 and −999 do not occur in this interval. Compared dates, headers and every one of 330,652 scaled values with decimal arithmetic. Zero differences.

| Object | SHA-256 |
|---|---|
| Source ZIP (202610 snapshot) | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged CSV / decompressed CSV | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| Committed gzip | `b49ece100f727e68ee07029f38b2f64ea13e00c22c0b0a2ea870cb7afeb3b7ca` |
