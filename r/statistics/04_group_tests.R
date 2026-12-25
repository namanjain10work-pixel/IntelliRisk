# IntelliRisk | Phase 2, module 4. Run from the project root.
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

# Exploratory tests. Repeated accounts and related transactions may make
# independent-observation assumptions imperfect. No records are removed.
association <- function(tab) {
  stopifnot(ncol(tab)==2, nrow(tab)>=2, all(rowSums(tab)>0), all(colSums(tab)>0))
  # Sample under independence conditional on the observed margins.
  set.seed(42)
  B <- 99999L
  fit <- chisq.test(tab, simulate.p.value=TRUE, B=B)
  X2 <- unname(fit$statistic)
  list(summary=data.frame(n=sum(tab), chi_squared=X2,
       simulations=B, monte_carlo_p=fit$p.value,
       cramer_v=sqrt(X2/sum(tab)), min_expected=min(fit$expected)),
       counts=data.frame(type=rownames(tab), n=as.numeric(rowSums(tab)),
       fraud=as.numeric(tab[,2]), expected_fraud=as.numeric(fit$expected[,2]),
       pearson_residual=as.numeric(fit$residuals[,2])))
}

amount_test <- function(x, group) {
  stopifnot(length(unique(x))>1, length(unique(group))>=2)
  fit <- kruskal.test(x, group)
  data.frame(n=length(x), H=unname(fit$statistic), df=unname(fit$parameter),
             p_value=fit$p.value)
}

if ("--self-test" %in% commandArgs(trailingOnly=TRUE)) {
  n <- c(CASH_IN=22117,CASH_OUT=35204,DEBIT=606,PAYMENT=33693,TRANSFER=8380)
  f <- c(0,65,0,0,60)
  ref <- association(cbind(legitimate=n-f, fraud=f))
  # Synthetic ranks only. The live amount test requires actual amounts.
  toy <- amount_test(1:6, rep(letters[1:3], each=2))
  stopifnot(abs(ref$summary$min_expected-.7575)<1e-8,
            ref$summary$monte_carlo_p<.001, sum(ref$counts$fraud)==125,
            abs(toy$H-32/7)<1e-8, toy$df==2)
  print(ref$summary,row.names=FALSE)
  print(ref$counts,row.names=FALSE)
  cat("PASS: reference fraud counts and synthetic rank test.\n")
} else {
  d <- read_sample()
  stopifnot(nrow(d)>0, !anyNA(d), all(d$fraud %in% 0:1), all(is.finite(d$amount)))
  a <- association(table(d$type_name, factor(d$fraud,levels=0:1)))
  k <- amount_test(d$amount,d$type_name)
  cat("Fraud and type | Pearson test with simulated p-value\n")
  print(a$summary, row.names=FALSE)
  print(a$counts, row.names=FALSE)
  cat("Amount by type | Kruskal-Wallis rank test\n")
  print(k[c("n","H","df")],row.names=FALSE)
  cat("p-value",format.pval(k$p_value, digits=5, eps=2.22e-16),"\n")
  out <- "data/processed"
  dir.create(out, recursive=TRUE, showWarnings=FALSE)
  write.csv(a$summary,file.path(out,"04_association.csv"),row.names=FALSE)
  write.csv(a$counts,file.path(out,"04_expected_counts.csv"),row.names=FALSE)
  write.csv(k,file.path(out,"04_amount_test.csv"),row.names=FALSE)
}
