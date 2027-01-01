dyn.load("target/reference.so")
clock <- function() .C("clock_seconds", double(1))[[1]]
args <- commandArgs(TRUE)
read <- function(file) readBin(file, double(), file.size(file)/8)
time_it <- function(fn, path) {
    for (i in 1:12) {
        start <- clock()
        result <- fn()
        elapsed <- clock() - start
        if (i > 3) cat(sprintf("%.9f\n", elapsed*1000))
    }
    writeBin(as.double(result), path)
}
if (args[1]=="forest") {
    suppressPackageStartupMessages(library(grf))
    d <- matrix(read(args[2]), ncol=13)
    x <- d[,1:9]
    y <- d[,10]
    w <- d[,11]
    m <- d[,12]
    e <- d[,13]
    time_it(function() {
        fit <- causal_forest(x,y,w,Y.hat=m,W.hat=e,num.trees=128,
            mtry=3,min.node.size=20,seed=2026,ci.group.size=1,
            num.threads=4,compute.oob.predictions=FALSE)
        predict(fit,x,num.threads=4)$predictions
    }, args[3])
} else {
    d <- matrix(read(args[1]), ncol=2)
    meta <- matrix(read(args[2]), nrow=2)
    blocks <- split(seq_len(nrow(d)),rep(seq_len(ncol(meta)), meta[1,]))
    nodes <- lapply(seq_along(blocks), function(j) {
        i <- blocks[[j]]
        list(x=d[i,1], y=d[i,2], mean=meta[2,j])
    })
    scan_node <- function(node) {
        x <- node$x
        n <- length(x)
        if (n<20 || x[1]==x[n]) return(c(0,0))
        k <- 10:(n-10)
        k <- k[x[k]<x[k+1]]
        if (!length(k)) return(c(0,0))
        gain <- (cumsum(node$y)[k]-k*node$mean)^2 / (k*(n-k))
        j <- which.max(gain)
        c(if(gain[j]>0) k[j] else 0,gain[j]*n)
    }
    time_it(function() vapply(nodes, scan_node, numeric(2)),args[3])
}
