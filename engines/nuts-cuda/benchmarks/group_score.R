# Optional vectorized base R reference. Use columns for contiguous groups.
args <- as.integer(commandArgs(trailingOnly = TRUE))
n <- args[1]
g <- args[2]
runs <- args[3]
reps <- args[4]
cached <- args[5] == 1
input <- file("stdin", "rb")
read_matrix <- function(n) matrix(readBin(input, double(), n*g, endian = "little"), n, g)
x <- read_matrix(n)
y <- read_matrix(n)
p <- read_matrix(3)
close(input)
fit <- function() {
  mx <- colMeans(x)
  my <- colMeans(y)
  dx <- x - rep(mx, each = n)
  dy <- y - rep(my, each = n)
  xx <- colSums(dx * dx)
  slope <- colSums(dx * dy) / xx
  r <- dy - rep(slope, each = n) * dx
  list(mx = mx, my = my, xx = xx, slope = slope, rss = colSums(r * r))
}
score <- function(l) {
  inv <- exp(-2 * p[3, 1])
  r <- (l$my - p[1, ]) - p[2, ] * l$mx
  delta <- l$slope - p[2, ]
  dr <- n * r
  db <- l$xx * delta
  dev <- (l$rss + db * delta + dr * r) * inv
  rbind(-n * (0.5 * log(2*pi) + p[3, 1]) - 0.5 * dev,
        dr * inv, (db + l$mx * dr) * inv, dev - n)
}
stats <- fit()
for (run in 0:runs) {
  start <- proc.time()[["elapsed"]]
  for (i in seq_len(reps)) result <- score(if (cached) stats else fit())
  ms <- (proc.time()[["elapsed"]] - start) * 1000 / reps
  if (run > 0) cat(sprintf("%.17g\n", ms))
}
cat(sprintf("%.17g\n", as.vector(result)))
