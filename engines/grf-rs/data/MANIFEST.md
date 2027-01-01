# Frozen inputs

Both files come from the supplied public data staging directory. The hashes identify the exact extracts. The staging directory did not include retrieval timestamps or extraction scripts.

| Committed path | Vintage and source | Rows excluding header | Columns | SHA-256 of committed bytes |
|---|---|---:|---:|---|
| sipp1991_401k.csv | 1991 Survey of Income and Program Participation, [401(k) study extract](https://docs.doubleml.org/stable/api/generated/doubleml.datasets.fetch_401K.html), copied unchanged from /tmp/sota-data/sipp1991_401k.csv | 9,915 | 14 | d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4 |
| ff49_daily_2000_2026.csv.gz | Kenneth French Data Library, [49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), daily decimal returns, 2000-01-03 through 2026-10-30 | 6,748 | 50 | 4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33 |

The second file is the output of `gzip -nc /tmp/sota-data/ff49_daily_2000_2026.csv`. The uncompressed SHA-256 is `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`. The 50 columns comprise a YYYYMMDD date and 49 returns. No reordering, resampling, imputation or rounding was applied to either input. Source data retain their original terms.
