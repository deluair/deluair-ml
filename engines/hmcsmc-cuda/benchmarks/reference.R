args <- commandArgs(trailingOnly=TRUE)
n <- as.integer(args[2])
chains <- as.integer(args[3])
steps <- as.integer(args[4])
f <- file(args[1], "rb")
eps <- readBin(f, double(), 1, endian="little")
x <- matrix(readBin(f, double(), 5*n, endian="little"), n, 5)
y <- readBin(f, double(), n, endian="little")
init <- matrix(readBin(f, double(), 10*chains, endian="little"), 10, chains)
close(f)
integrate_batch <- function(q, p) {
    for (k in 0:steps) {
        r <- y - x %*% q
        g <- crossprod(x, 5*r/(4+r*r)) - q
        p <- p + (if(k==0 || k==steps) eps/2 else eps)*g
        if (k < steps) q <- q + eps*p
    }
    rbind(q,p)
}
options(digits=17)
for (i in 1:10) {
    q <- init[1:5,,drop=FALSE]
    p <- init[6:10,,drop=FALSE]
    start <- Sys.time()
    result <- integrate_batch(q,p)
    cat(as.numeric(difftime(Sys.time(),start,units="secs"))*1000,"\n")
}
cat(as.vector(result),sep="\n")
