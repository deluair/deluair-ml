args <- commandArgs(TRUE)
x <- data.table::fread(args[1], nThread=1L)$cell
reps <- as.integer(args[2])
fit <- function(x) {
  groups <- max(x) %/% 4L + 1L
  h <- array(tabulate(1L + x + 4L*groups*((seq_along(x)-1L) %% 5L),
                      20L*groups), c(4, groups, 5))
  train <- as.vector(rowSums(h, dims=2)) - h
  a <- train[1,,]; b <- train[2,,]; c1 <- train[3,,]; d <- train[4,,]
  e <- (c1+d)/(a+b+c1+d)
  m0 <- b/(a+b); m1 <- d/(c1+d)
  s <- h
  s[1,,] <- m1-m0+m0/(1-e)
  s[2,,] <- m1-m0+(m0-1)/(1-e)
  s[3,,] <- m1-m0-m1/e
  s[4,,] <- m1-m0+(1-m1)/e
  moment <- function(v) c(sum(v), rowSums(colSums(v)))
  n <- moment(h)
  avg <- moment(h*s)/n
  as.vector(rbind(avg, sqrt(pmax(0, moment(h*s*s)/n-avg^2)/(n-1))))
}
start <- proc.time()[["elapsed"]]
for (i in seq_len(reps)) out <- fit(x)
cat(sprintf("%.17g", c((proc.time()[["elapsed"]]-start)*1000/reps, out)))
