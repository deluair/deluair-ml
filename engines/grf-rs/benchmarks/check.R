source("bindings/grf.R")
d <- datasets::ToothGrowth
x <- with(d, cbind(dose, len, as.double(supp == "OJ")))
stopifnot(nrow(x) == 60L, all.equal(x[, 2] * 10, round(x[, 2] * 10)) == TRUE)
writeBin(as.double(x), "target/trial.bin")
pred <- grf(1, x, 1, query = matrix(unique(x[,1])), trees = 128, se = TRUE)
stopifnot(all(is.finite(pred)), all(pred[,2] > 0))
writeBin(as.double(pred), "target/r.bin")
