# IntelliRisk | Phase 2, module 1. Run from the project root.
# Requires base R and the PostgreSQL client already used for the import.
read_sample <- function() {
  path <- tempfile(fileext = ".csv")
  on.exit(unlink(path))
  query <- paste(
    "COPY (SELECT t.amount, tt.type_name, t.actual_is_fraud::int AS fraud",
    "FROM public.transactions t JOIN public.transaction_types tt USING (transaction_type_id)",
    "WHERE t.dataset_key = 'ealaxi/paysim1-v1') TO STDOUT WITH CSV HEADER"
  )
  # psql prompts on the terminal. No password appears in the command or file.
  status <- system2("psql", c("-X", "-q", "-W", "-v", "ON_ERROR_STOP=1",
    "-h", "localhost", "-U", "intellirisk_user", "-d", "intellirisk",
    "-c", shQuote(query)), stdout = path)
  if (status != 0) stop("PostgreSQL query failed. Check the terminal error.")
  read.csv(path, stringsAsFactors = FALSE)
}

describe <- function(x) {
  q <- unname(quantile(x, c(.25, .5, .75), type = 7))
  spread <- q[3] - q[1]
  lower <- q[1] - 1.5 * spread
  upper <- q[3] + 1.5 * spread
  # Sample variance and SD match PostgreSQL VAR_SAMP and STDDEV_SAMP.
  # Shape uses raw standardized central moments, with normal excess kurtosis 0.
  centered <- x - mean(x)
  scale0 <- sqrt(mean(centered^2))
  z <- if (scale0 > 0) centered / scale0 else NA_real_
  c(n = length(x), total = sum(x), min = min(x), q1 = q[1], median = q[2],
    mean = mean(x), q3 = q[3], max = max(x), variance = var(x), sd = sd(x),
    iqr = spread, skewness = mean(z^3), excess_kurtosis = mean(z^4) - 3,
    lower_fence = lower, upper_fence = upper,
    outliers = sum(x < lower | x > upper))
}

main <- function(d) {
  stopifnot(nrow(d) > 0, !anyNA(d), all(is.finite(d$amount)),
            all(d$amount >= 0), all(d$fraud %in% 0:1))
  x <- d$amount
  s <- describe(x)
  cat("Amount statistics\n")
  print(round(s, 4), digits = 14)
  flagged <- x < s["lower_fence"] | x > s["upper_fence"]
  cat("\nOutlier status versus known fraud labels\n")
  print(table(outlier = flagged, fraud = d$fraud))
  groups <- split(d, d$type_name)
  by_type <- do.call(rbind, lapply(groups, function(g) {
    c(n = nrow(g), fraud = sum(g$fraud), rate_pct = 100 * mean(g$fraud),
      median = median(g$amount), mean = mean(g$amount))
  }))
  print(round(by_type, 4), digits = 12)
  if (length(x) == 100000) {
    observed <- c(fraud = sum(d$fraud), round(s[c("min","max","mean","sd","total")], 2))
    expected <- c(fraud = 125, min = 0.17, max = 64234448.19, mean = 180152.23,
                  sd = 619088.34, total = 18015223400.58)
    if (any(abs(observed - expected) > 0.001)) {
      print(rbind(observed, expected))
      stop("Check the dataset and seed against the original SQL results.")
    }
    cat("\nPASS: 100,000 rows and six SQL reference values match.\n")
  } else cat("Original sample comparison skipped because the row count changed.\n")
  dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)
  write.csv(as.data.frame(t(s)), "data/processed/amount_summary.csv", row.names = FALSE)
  write.csv(data.frame(type = rownames(by_type), by_type),
            "data/processed/type_summary.csv", row.names = FALSE)
}

if ("--self-test" %in% commandArgs(trailingOnly = TRUE)) {
  s <- describe(1:5)
  stopifnot(s["median"] == 3, s["variance"] == 2.5, s["iqr"] == 2,
            abs(s["skewness"]) < 1e-10, abs(s["excess_kurtosis"] + 1.3) < 1e-10,
            describe(c(1,2,3,4,100))["outliers"] == 1)
  cat("PASS: descriptive statistics self-test.\n")
} else main(read_sample())
