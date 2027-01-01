suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
f <- file(args[2], "rb")
ints <- function(k) readBin(f, integer(), k, endian="little")
doubles <- function(k) readBin(f, numeric(), k, endian="little")
n <- ints(1)
if (args[1] != "network") {
    s <- ints(1)
    off <- doubles(n-s)
    diag <- doubles(n)
    rhs <- doubles(n)
    A <- bandSparse(n, k=c(0,s), diagonals=list(diag,off), symmetric=TRUE)
    fac <- Cholesky(A, perm=FALSE, LDL=TRUE, super=FALSE)
    if (args[1] == "numeric") {
        kernel <- function() solve(update(fac,A), rhs, system="A")
    } else {
        kernel <- function() solve(fac, rhs, system="A")
    }
} else {
    nz <- ints(1)
    p <- ints(n+1)
    i <- ints(nz)
    A <- sparseMatrix(i=i,p=p,x=doubles(nz),dims=c(n,n),index1=FALSE)
    rhs <- matrix(doubles(n*32),nrow=n,byrow=TRUE)
    fac <- lu(A, order=0L)
    kernel <- function() solve(fac, rhs)
}
close(f)
batch <- as.integer(args[4])
for (run in seq_len(as.integer(args[3])+2L)) {
    start <- Sys.time()
    for (j in seq_len(batch)) x <- kernel()
    elapsed <- as.numeric(difftime(Sys.time(),start,units="secs"))
    if (run > 2) cat(sprintf("%.17g\n",1000*elapsed/batch))
}
writeBin(as.double(t(as.matrix(x))),args[5],endian="little")
