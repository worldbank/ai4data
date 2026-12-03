# Regenerates the outliertree reference files that tests/test_anomaly_detection_outliertree.py compares against.
#
#   Rscript make_outliertree_reference.R    # needs macroanomaly and outliertree installed
#
# macroanomaly::detect(.method = "outliertree") on (a) the synthetic panel of make_reference.R and
# (b) a planted "shock" panel: every geography has the same shock in 2010 except two, which have none.
# After the series are standardised those two sit far from the others in 2010, a value that is unremarkable
# overall and extreme given the period. Each file holds the R flag for several parameter settings.
suppressMessages({library(macroanomaly); library(outliertree)})

run <- function(panel, settings) {
  nrm <- suppressWarnings(normalize(panel, .value_col = "value", .country_col = "geography_id",
                                    .indicator_col = "indicator_id", .time_col = "period",
                                    .detrend = TRUE, .impute = TRUE))
  out <- as.data.frame(nrm)[, c("indicator_id", "geography_id", "period", "value", "Zscore", "Imputed")]
  names(out) <- c("indicator_id", "geography_id", "period", "value", "zscore", "is_imputed")
  for (nm in names(settings)) {
    capture.output(det <- suppressWarnings(detect(nrm, .method = "outliertree", .additional_cols = TRUE,
                                                  .args = list(outliertree = settings[[nm]]))))
    d <- as.data.frame(det)
    key <- paste(d$indicator_id, d$geography_id, d$period)
    out[[paste0("flag_", nm)]] <- as.integer(d$outlier_indicator[match(paste(out$indicator_id, out$geography_id, out$period), key)])
  }
  out
}
settings <- list(default = list(), z6 = list(z_outlier = 6, z_norm = 3), z4 = list(z_outlier = 4, z_norm = 3.5),
                 z3 = list(z_outlier = 3, z_norm = 2.67))

panel <- read.csv("panel.csv")
write.csv(run(panel, settings), "outliertree_panel.csv", row.names = FALSE)

set.seed(11)
rows <- list()
for (cc in sprintf("G%02d", 1:60)) {
  yr <- 2000:2024; n <- length(yr)
  x <- 20 + cumsum(rnorm(n, 0.3, 0.4)) + rnorm(n, 0, 0.6)
  if (!cc %in% c("G07", "G41")) x[yr == 2010] <- x[yr == 2010] + 9
  rows[[length(rows) + 1]] <- data.frame(indicator_id = "IND.S", geography_id = cc, period = yr, value = x)
}
shock <- do.call(rbind, rows)
write.csv(shock, "outliertree_shock_panel.csv", row.names = FALSE)
write.csv(run(shock, settings), "outliertree_shock.csv", row.names = FALSE)
