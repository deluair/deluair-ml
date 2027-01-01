# Nominal Treasury zero-coupon yields

VERIFIED 2026-12-31 against the staged Federal Reserve Board staff file and its [series description](https://www.federalreserve.gov/data/nominal-yield-curve.htm). The [historical download](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv) is revisable. The staged snapshot runs from 1961-06-14 through 2026-12-18. The last observation identifies this vintage. The original retrieval timestamp is unknown.

| File | Data rows | Columns | SHA-256 |
| --- | ---: | ---: | --- |
| Staged `/tmp/sota-data/feds200628.csv.gz` | 17,093 | 100 | `7bef895bfc687ab9ac9c801cc6548c934a184d08b7abc4a662ec8e9199eaa0e5` |
| [gsw.csv.gz](gsw.csv.gz) | 17,093 | 31 | `7a33a1e7059f9ec6f2d8e108108015d3364b2edb33ac94eec69d085bb12a3ddb` |
| Uncompressed CSV | 17,093 | 31 | `46288fdd176333d0019fa4525e19dd4447fc883589b75d0d85c3d87b8c280b01` |

Skip the nine preamble lines. Select Date and SVENY01 through SVENY30 in order, without numeric conversion. Write CSV with a header and LF endings, then compress with `gzip -n -9`. SVENYnn is the continuously compounded zero-coupon yield in percent for maturity nn years. These are fitted estimates. Preserve NA, including 751 entirely missing dates. There are 383,792 observed date–maturity pairs.
