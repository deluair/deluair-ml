args <- commandArgs(trailingOnly = TRUE)
m <- as.integer(args[2])
n <- as.integer(args[3])
paths <- matrix(readBin(args[1], "double", n * m), nrow = n)
# Columns of x contain all industries on the same date.
x <- t(paths)
evaluate <- function(x, omega, alpha, gamma, beta) {
    h <- rep(0.01, m)
    loss <- dw <- da <- dg <- db <- sw <- sa <- sg <- sb <- numeric(m)
    for (k in seq_len(n)) {
        r <- x[,k] * 10
        q <- r*r
        neg <- q*(r < 0)
        e <- h-q
        loss <- loss+e*e
        de <- 2*e
        sw <- sw+de*dw
        sa <- sa+de*da
        sg <- sg+de*dg
        sb <- sb+de*db
        dw <- 1+beta*dw
        da <- q+beta*da
        dg <- neg+beta*dg
        db <- h+beta*db
        h <- omega+alpha*q+gamma*neg+beta*h
    }
    cbind(loss,sw,sa,sg,sb)/n
}
for (i in -2:9) {
    start <- Sys.time()
    values <- evaluate(x,0.0005,0.05,0.08,0.86)
    ms <- as.numeric(difftime(Sys.time(), start, units="secs"))*1000
    if (i > 0) cat(sprintf("%.17g\n",ms))
}
for (v in as.vector(t(values))) cat(sprintf("%.17g\n",v))
