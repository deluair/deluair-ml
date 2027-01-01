library(grf)
d <- data.table::fread(commandArgs(TRUE)[1], data.table=FALSE)
x <- as.matrix(d[c("age","inc","educ","fsize","marr","twoearn","db","pira","hown")])
w <- d$e401
y <- d$net_tfa
start <- proc.time()[["elapsed"]]
set.seed(42)
fold <- sample(rep_len(1:5,length(w)))
gamma <- numeric(length(w))
for (k in 1:5) {
  test <- fold == k
  train <- !test
  nuisance <- function(rows, target, offset) {
    rf <- regression_forest(x[rows,], target[rows], num.trees=50, seed=42+k+offset,
                            compute.oob.predictions=FALSE)
    predict(rf,x[test,])$predictions
  }
  e <- pmax(.02, pmin(.98,nuisance(train,w,1000)))
  m0 <- nuisance(train & w==0,y,3000)
  m1 <- nuisance(train & w==1,y,4000)
  gamma[test] <- m1-m0+w[test]*(y[test]-m1)/e-(1-w[test])*(y[test]-m0)/(1-e)
}
stage <- regression_forest(x,gamma,num.trees=50,seed=5042)
stopifnot(all(is.finite(predict(stage)$predictions)))
ate <- mean(gamma)
se <- sd(gamma)/sqrt(length(w))
cat(sprintf("%.17g",c((proc.time()[["elapsed"]]-start)*1000,ate,se)))
