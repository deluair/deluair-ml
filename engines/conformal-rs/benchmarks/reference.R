args <- commandArgs(TRUE)
dates <- as.integer(args[1])
y <- matrix(readBin(args[2], "double", n = 49L * dates), nrow = dates)
kernel <- function(y) {
    out <- matrix(0, 2L, (nrow(y) - 252L) * ncol(y))
    k <- 0L
    for (i in seq_len(ncol(y))) {
        level <- 0.125
        scores <- abs(y[, i])
        for (j in 253L:nrow(y)) {
            rank <- 253L - floor(253 * level)
            q <- if (rank > 252L) Inf else if (rank < 1L) -Inf else {
                window <- scores[(j-252L):(j-1L)]
                sort.int(window, partial = rank)[rank]
            }
            k <- k + 1L
            out[, k] <- c(-q, q)
            level <- level + (0.125 - (scores[j] > q)) / 256
        }
    }
    out
}
for (r in seq_len(11L)) {
    start <- proc.time()[["elapsed"]]
    out <- kernel(y)
    elapsed <- proc.time()[["elapsed"]] - start
    if (r > 2L) cat(sprintf("%.0f\n", elapsed * 1e9), file = stderr())
}
writeBin(as.vector(out), args[3])
