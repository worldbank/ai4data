# Reference outputs for tests/test_anomaly_detection_extras.py (robustmean CAPA, kalman and seadec imputation).
#
#   Rscript make_extras_reference.R     # needs the anomaly and imputeTS packages
#
# Seeded synthetic series; every output column is what the R function returns:
#   capa_robustmean.csv   anomaly::capa(type = "robustmean") on standardised series
#   impute_kalman.csv     imputeTS::na_kalman(x)   (model = "StructTS", smooth = TRUE)
#   impute_seadec.csv     imputeTS::na_seadec(x)   (algorithm = "interpolation")
suppressMessages({library(anomaly); library(imputeTS)})
set.seed(4242)
fmt <- function(x) paste(format(x, digits = 17, trim = TRUE), collapse = " ")

# --- CAPA robustmean: collective runs, some with outliers inside, some with point anomalies
rows <- list()
for (i in 1:90) {
  n <- sample(15:60, 1); x <- rnorm(n)
  if (i %% 2 == 0) x[sample(n, sample(1:3, 1))] <- sample(c(-1, 1), 1) * runif(1, 4, 10)
  if (i %% 3 != 1) {
    s <- sample(3:(n - 6), 1); l <- sample(2:6, 1)
    x[s:(s + l - 1)] <- x[s:(s + l - 1)] + sample(c(-1, 1), 1) * runif(1, 2, 5)
    if (i %% 2 == 0) x[s + 1] <- x[s + 1] + sample(c(-1, 1), 1) * runif(1, 3.5, 9)
  }
  x <- (x - mean(x)) / sd(x)
  for (msl in c(1, 2, 3)) {
    r <- capa(x, type = "robustmean", min_seg_len = msl)
    ca <- collective_anomalies(r); pa <- tryCatch(point_anomalies(r), error = function(e) data.frame())
    rows[[length(rows) + 1]] <- data.frame(id = i, min_seg_len = msl, beta = "", beta_tilde = "", x = fmt(x),
      collective = paste(if (nrow(ca)) paste(ca$start, ca$end, sep = "-"), collapse = ","),
      points = paste(if (nrow(pa)) pa$location, collapse = ","))
  }
}
# explicit penalties
for (i in 1:20) {
  x <- rnorm(40); x[10:13] <- x[10:13] + 3; x[30] <- 7; x <- (x - mean(x)) / sd(x)
  r <- capa(x, beta = 6, beta_tilde = 9, type = "robustmean", min_seg_len = 2)
  ca <- collective_anomalies(r); pa <- tryCatch(point_anomalies(r), error = function(e) data.frame())
  rows[[length(rows) + 1]] <- data.frame(id = 1000 + i, min_seg_len = 2, beta = "6", beta_tilde = "9", x = fmt(x),
    collective = paste(if (nrow(ca)) paste(ca$start, ca$end, sep = "-"), collapse = ","),
    points = paste(if (nrow(pa)) pa$location, collapse = ","))
}
write.csv(do.call(rbind, rows), "capa_robustmean.csv", row.names = FALSE)

# --- imputation: series with interior gaps (single values and runs); trend only (frequency 1) or seasonal
make_series <- function(n, period) {
  tr <- cumsum(rnorm(n, 0.3, 0.6)) + 10
  se <- if (period > 1) 3 * sin(2 * pi * seq_len(n) / period + runif(1, 0, 6)) else 0
  tr + se + rnorm(n, 0, 0.5)
}
holes <- function(x) {
  n <- length(x)
  for (k in seq_len(sample(1:3, 1))) { s <- sample(3:(n - 3), 1); x[s:min(n - 1, s + sample(0:3, 1))] <- NA }
  x
}
kal <- list(); sea <- list()
for (i in 1:40) {
  period <- c(1, 4, 12)[(i - 1) %% 3 + 1]
  n <- if (period == 12) sample(36:72, 1) else sample(20:50, 1)
  x <- holes(make_series(n, period)); tsx <- ts(x, frequency = period)
  k <- tryCatch(as.numeric(na_kalman(tsx)), error = function(e) rep(NA_real_, n))
  kal[[length(kal) + 1]] <- data.frame(id = i, period = period, x = fmt(x), imputed = fmt(k))
  if (period > 1) {
    s <- suppressWarnings(as.numeric(na_seadec(tsx)))
    sea[[length(sea) + 1]] <- data.frame(id = i, period = period, x = fmt(x), imputed = fmt(s))
  }
}
# seadec on short seasonal series (fewer than two periods) and with gaps near the edges
for (i in 41:46) {
  x <- make_series(6, 4); x[3] <- NA; tsx <- ts(x, frequency = 4)
  sea[[length(sea) + 1]] <- data.frame(id = i, period = 4, x = fmt(x), imputed = fmt(suppressWarnings(as.numeric(na_seadec(tsx)))))
}
for (i in 47:60) {
  x <- make_series(40, 4); x[c(1, 2)] <- NA; if (i %% 2 == 0) x[39:40] <- NA; x[20] <- NA; tsx <- ts(x, frequency = 4)
  sea[[length(sea) + 1]] <- data.frame(id = i, period = 4, x = fmt(x), imputed = fmt(suppressWarnings(as.numeric(na_seadec(tsx)))))
}
write.csv(do.call(rbind, kal), "impute_kalman.csv", row.names = FALSE)
write.csv(do.call(rbind, sea), "impute_seadec.csv", row.names = FALSE)
