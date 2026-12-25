# IntelliRisk | Module 3 | Base R and psql. Run from the project root.
# The categories were selected after inspecting this sample, so treat the
# comparison as exploratory. Intervals assume independent Bernoulli trials.
read_counts <- function() {
  path <- tempfile(fileext = ".csv")
  on.exit(unlink(path))
  query <- paste(
    "COPY (SELECT tt.type_name, count(*) AS n,",
    "count(*) FILTER (WHERE t.actual_is_fraud) AS fraud,",
    "count(*) FILTER (WHERE t.actual_is_fraud IS NULL) AS missing_labels",
    "FROM public.transactions t JOIN public.transaction_types tt USING (transaction_type_id)",
    "WHERE t.dataset_key = 'ealaxi/paysim1-v1' GROUP BY tt.type_name ORDER BY tt.type_name",
    ") TO STDOUT WITH CSV HEADER")
  status <- system2("psql", c("-X","-q","-W","-v","ON_ERROR_STOP=1",
    "-h","localhost","-U","intellirisk_user","-d","intellirisk",
    "-c",shQuote(query)), stdout=path)
  if (status != 0) stop("PostgreSQL query failed.")
  read.csv(path, stringsAsFactors=FALSE)
}

# Wilson score intervals remain informative even when no fraud was observed.
wilson <- function(k,n) {
  z <- qnorm(.975)
  p <- k/n
  denominator <- 1 + z^2/n
  center <- (p + z^2/(2*n))/denominator
  half <- z * sqrt(p*(1-p)/n + z^2/(4*n^2))/denominator
  data.frame(rate_pct=100*p, low95_pct=ifelse(k==0,0,100*(center-half)),
             high95_pct=ifelse(k==n,100,100*(center+half)))
}

analyse <- function(d) {
  stopifnot(nrow(d)>0, !anyNA(d), all(d$missing_labels==0),
            !anyDuplicated(d$type_name), all(d$n>0), all(d$fraud>=0),
            all(d$fraud<=d$n), all(c("TRANSFER","CASH_OUT") %in% d$type_name))
  totals <- data.frame(type_name="ALL",n=sum(d$n),fraud=sum(d$fraud))
  rates <- rbind(totals,d[c("type_name","n","fraud")])
  rates <- cbind(rates,wilson(rates$fraud,rates$n))
  pair <- d[match(c("TRANSFER","CASH_OUT"),d$type_name),]
  counts <- cbind(fraud=pair$fraud, legitimate=pair$n-pair$fraud)
  rownames(counts) <- pair$type_name
  # Null hypothesis: fraud odds are equal across the two types.
  test <- fisher.test(counts, alternative="two.sided")
  p <- pair$fraud/pair$n
  comparison <- data.frame(rate_ratio=if(p[2]>0) p[1]/p[2] else NA_real_,
    difference_percentage_points=100*(p[1]-p[2]), fisher_p=test$p.value)
  list(rates=rates, comparison=comparison)
}

demo <- "--self-test" %in% commandArgs(trailingOnly=TRUE)
if (demo) {
  d <- data.frame(type_name=c("CASH_IN","CASH_OUT","DEBIT","PAYMENT","TRANSFER"),
    n=c(22117,35204,606,33693,8380),fraud=c(0,65,0,0,60),missing_labels=0)
} else d <- read_counts()
result <- analyse(d)
if (demo) {
  stopifnot(result$rates$n[1]==100000, result$rates$fraud[1]==125,
            abs(result$rates$rate_pct[1]-.125)<1e-9,
            all(result$rates$high95_pct>0), result$comparison$fisher_p<.001,
            abs(result$comparison$rate_ratio-3.88)<.01,
            abs(wilson(0,10)$high95_pct-27.75328)<.0001)
  cat("PASS: reference counts, Wilson intervals and Fisher test.\n")
} else {
  dir.create("data/processed",recursive=TRUE,showWarnings=FALSE)
  write.csv(result$rates,"data/processed/03_fraud_rates.csv",row.names=FALSE)
  write.csv(result$comparison,"data/processed/03_transfer_vs_cashout.csv",row.names=FALSE)
}
print(result$rates,row.names=FALSE,digits=5)
cat("TRANSFER versus CASH_OUT (exploratory, two-sided)\n")
print(result$comparison,row.names=FALSE,digits=5)
