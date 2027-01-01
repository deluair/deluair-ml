# Empirical inputs

The exact inputs were the staged CSVs in `/tmp/sota-data/`. Both staged files carry a 2026-12-25 modification date. Counts exclude the header. The upstream links describe the series and survey sample. The staging directory supplied no upstream download timestamp or release ID. Use the hashes below to identify the extracts.

| File | Observation vintage | Rows | Columns | SHA-256 of committed bytes |
|---|---|---:|---:|---|
| `sipp1991_401k.csv` | 1991 SIPP | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| `ff49_daily_2000_2026.csv.gz` | 2000-01-03 through 2026-10-30 | 6,748 | 50 | `4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33` |

## SIPP

The [1991 Survey of Income and Program Participation household extract](https://docs.doubleml.org/stable/examples/py_double_ml_pension.html) is the Chernozhukov–Hansen 401(k) application. See the [variable descriptions and references](https://docs.doubleml.org/stable/api/generated/doubleml.datasets.fetch_401K.html). The staged CSV was copied byte for byte. The example models net financial assets (`net_tfa`, dollars) against eligibility (`e401`), age, income and education. Participation (`p401`) is a separate variable.

## Industry returns

Kenneth R. French [Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), [49 Industry Portfolios, daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). The staged `ff49_daily_2000_2026.csv` contains YYYYMMDD and 49 decimal returns. The header does not specify portfolio weighting. Its SHA-256 before `gzip -nc` is `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`.

The benchmark takes two trading-day lags within each industry, then stacks each date in source column order. It retains 6,746 dates from 2000-01-05 to 2026-10-30, or 330,554 distinct date/industry pairs. The seven columns are date, industry, return, first lag, second lag, absolute first lag and the previous day's simple average across the 49 industries. The generated CSV SHA-256 is `fbbf7068c2586a81fa7a2734c8478608e57eb7b4ffee9e2b7b33dc00ef2cdebc` with the versions in the receipt. Regenerate it with `python3 benchmarks/run_benchmarks.py --panel target/panel.csv` after creating `target/`.
