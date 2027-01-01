# Empirical inputs

Verified on 2026-12-31. Counts exclude the header. SHA-256 covers the exact CSV bytes.

| File | Vintage | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| [sipp1991_401k.csv](sipp1991_401k.csv) | 1991 SIPP, 1990 reference year | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| [flights2013.csv](flights2013.csv) | 2013 | 336,776 | 3 | `2f5dcdea68b54b0088f7a801d41eeed201530f19a5e210fcbcecfdd807543fb0` |

## Household savings

Byte copy of the supplied public extract `/tmp/sota-data/sipp1991_401k.csv`. The [DoubleML sample description](https://docs.doubleml.org/dev/examples/py_double_ml_pension_qte.html) documents the Survey of Income and Program Participation analytic sample, outcome definition and eligibility count. The file contains 3,682 eligible households. The staged file is the source of record for ordering and serialization. Its upstream export script and version were not supplied.

The continuous outcome is net financial assets (`net_tfa`, dollars). Eligibility (`e401`) and participation (`p401`) are separate binary variables. For the binary benchmark, use positive net financial assets and eligibility, stratified by floor(income / 10,000) clipped to 0 through 9. This pools negative incomes with the lowest band and all incomes of $90,000 or more in the highest band.

## Flight records

Derived from the Bureau of Transportation Statistics data distributed in [nycflights13](https://nycflights13.tidyverse.org/reference/flights.html). The [source R data file](https://raw.githubusercontent.com/tidyverse/nycflights13/main/data/flights.rda) retrieved 2026-12-31 contained 336,776 records and 19 fields. Its SHA-256 was `30252b3d787e832c1f7c9cb5adf270ea595f54e5dcb1d96778463a58ff79e714`. Check this digest before reproducing from the moving upstream branch.

The extract preserves order, departure month, a scheduled departure at or after noon (`pm`), and arrival delay of at least 15 minutes (`late`). Missing delays remain NA. The numerical benchmark omits 9,430 incomplete records, leaving 327,346. No replication or imputation.

```r
load("flights.rda")
write.csv(data.frame(month=flights$month,
                     pm=as.integer(flights$hour >= 12),
                     late=as.integer(flights$arr_delay >= 15)),
          "data/flights2013.csv", row.names=FALSE, quote=FALSE)
```

For each binary workload the runner writes a temporary one-column CSV with header `cell` and value `4 * group + 2 * treatment + outcome`. Flight group is month minus one. The receipt includes the two derived file digests. All engines read identical bytes in each comparison.
