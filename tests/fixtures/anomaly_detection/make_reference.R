# Regenerates the reference outputs that tests/test_anomaly_detection_parity.py compares against.
#
#   Rscript make_reference.R      # needs macroanomaly (and so anomaly, feasts, pracma) installed
#
# The panel is synthetic (seeded); the reference columns are what the R packages return:
#   zscore, ts/hampel flags  <- macroanomaly::normalize() and detect()
#   capa flags               <- anomaly::capa() on each series' zscore (macroanomaly's own assembly of
#                               the flags drops a few positions; see the test)
#   supsmu / capa random     <- stats::supsmu and anomaly::capa on random series
suppressMessages({library(macroanomaly); library(anomaly)})
set.seed(2026)
rows <- list()
for (ind in sprintf("IND.%02d", 1:5)) for (cc in sprintf("C%02d", 1:8)) {
  n <- 25; yr <- 2000:2024
  x <- 50 + cumsum(rnorm(n, 0.4, 1)) + rnorm(n)
  k <- sample(0:3, 1)
  if (k >= 1) x[sample(4:21, 1)] <- x[sample(4:21, 1)] + sample(c(-1, 1), 1) * runif(1, 8, 15)
  if (k >= 2) { s <- sample(5:18, 1); x[s:(s + 2)] <- x[s:(s + 2)] + 7 }
  if (k == 3) x[(n - 3):n] <- x[n - 4]                      # a constant tail
  x[sample(n, sample(0:3, 1))] <- NA                          # missing values (and a gap)
  d <- data.frame(indicator_id = ind, geography_id = cc, period = yr, value = x)
  if (runif(1) < 0.3) d <- d[-sample(5:20, 1), ]              # a gap in the time index
  rows[[length(rows) + 1]] <- d
}
panel <- do.call(rbind, rows)
write.csv(panel, "panel.csv", row.names = FALSE)

nrm <- normalize(panel, .value_col = "value", .country_col = "geography_id", .indicator_col = "indicator_id",
                 .time_col = "period", .detrend = TRUE, .impute = TRUE)
det <- detect(nrm, .method = c("zscore", "tsoutlier", "hampel"), .additional_cols = TRUE)
ref <- as.data.frame(det)[, c("indicator_id", "geography_id", "period", "value", "Zscore", "Imputed",
                              "outlier_indicator_zscore", "outlier_indicator_tsoutlier", "outlier_indicator_hampel")]
names(ref) <- c("indicator_id", "geography_id", "period", "value", "zscore", "is_imputed", "zscore_flag", "tsoutlier_flag", "hampel_flag")
cap <- do.call(rbind, lapply(split(ref, list(ref$indicator_id, ref$geography_id), drop = TRUE), function(g) {
  g <- g[order(g$period), ]
  f <- rep(0, nrow(g))
  if (!any(is.na(g$zscore))) {
    r <- capa(g$zscore, type = "meanvar", min_seg_len = 2)
    ca <- collective_anomalies(r); for (i in seq_len(nrow(ca))) f[ca$start[i]:ca$end[i]] <- 1
    pa <- point_anomalies(r); if (nrow(pa)) f[pa$location] <- 1
  }
  data.frame(indicator_id = g$indicator_id, geography_id = g$geography_id, period = g$period, capa_flag = f)
}))
ref <- merge(ref, cap, by = c("indicator_id", "geography_id", "period"))
write.csv(ref, "reference.csv", row.names = FALSE)

rows <- list()
for (i in 1:60) {
  n <- sample(12:60, 1); x <- rnorm(n)
  if (i %% 2 == 0) x[sample(n, 1)] <- sample(c(-1, 1), 1) * runif(1, 4, 9)
  if (i %% 3 == 0) { s <- sample(3:(n - 4), 1); x[s:(s + 2)] <- x[s:(s + 2)] * 3 + 2 }
  x <- (x - mean(x)) / sd(x)
  for (type in c("meanvar", "mean")) for (msl in c(2, 3)) {
    r <- capa(x, type = type, min_seg_len = msl)
    ca <- collective_anomalies(r); pa <- point_anomalies(r)
    rows[[length(rows) + 1]] <- data.frame(id = i, type = type, min_seg_len = msl, x = paste(format(x, digits = 17), collapse = " "),
      collective = paste(if (nrow(ca)) paste(ca$start, ca$end, sep = "-"), collapse = ","),
      points = paste(if (nrow(pa)) pa$location, collapse = ","))
  }
}
write.csv(do.call(rbind, rows), "capa_random.csv", row.names = FALSE)

rows <- list()
for (i in 1:40) { n <- sample(8:50, 1); x <- cumsum(rnorm(n)) + 3 * sin(seq_len(n) / 4)
  rows[[i]] <- data.frame(id = i, x = paste(format(x, digits = 17), collapse = " "), smooth = paste(format(stats::supsmu(seq_len(n), x)$y, digits = 17), collapse = " ")) }
write.csv(do.call(rbind, rows), "supsmu_random.csv", row.names = FALSE)
