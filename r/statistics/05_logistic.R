# IntelliRisk | Phase 2, module 5. Run from the project root.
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

# Exploratory inference only. Zero-event categories would cause separation
# with ordinary type indicators. Keep all source rows intact in PostgreSQL.
fit_model <- function(formula, x, label) {
  fit <- glm(formula, data=x, family=binomial(), control=glm.control(maxit=60))
  if (!fit$converged || fit$boundary || anyNA(coef(fit)))
    stop("Unstable fit. Check separation and predictor variation.")
  b <- coef(summary(fit))
  beta <- b[,1]
  se <- b[,2]
  z <- qnorm(.975)
  data.frame(model=label, term=rownames(b), beta=beta, std_error=se,
             odds_ratio=exp(beta), low95=exp(beta-z*se),
             high95=exp(beta+z*se), p_value=b[,4], row.names=NULL)
}

analyse <- function(d) {
  stopifnot(!anyNA(d), all(d$fraud %in% 0:1), all(is.finite(d$amount)))
  x <- subset(d, type_name %in% c("CASH_OUT","TRANSFER"))
  if (any(x$amount <= 0)) stop("Amount doubling requires positive amounts. Review zero or negative values.")
  x$transfer <- as.integer(x$type_name=="TRANSFER")
  counts <- table(factor(x$transfer,levels=0:1),factor(x$fraud,levels=0:1))
  if (any(counts==0)) stop("Each selected type needs both labels.")
  # One unit is a doubling. Centering makes the intercept refer to 100,000.
  x$log2_amount <- log2(x$amount/100000)
  crude <- fit_model(fraud ~ transfer, x, "type_only")
  adjusted <- fit_model(fraud ~ transfer + log2_amount, x, "adjusted")
  # The unadjusted type coefficient must reproduce the sample odds ratio.
  observed <- (counts[2,2]/counts[2,1])/(counts[1,2]/counts[1,1])
  stopifnot(abs(crude$odds_ratio[2]/observed-1)<1e-5)
  cat("Included:", nrow(x), "| Fraud labels:", sum(x$fraud),
      "| Outside comparison:", nrow(d)-nrow(x), "\n")
  rbind(crude, adjusted)
}

if ("--self-test" %in% commandArgs(trailingOnly=TRUE)) {
  # Reproduce the known contingency table. Amounts here are synthetic.
  test <- data.frame(type_name=rep(c("CASH_OUT","TRANSFER"),c(35204,8380)),
                     fraud=rep(c(1,0,1,0),c(65,35139,60,8320)),
                     amount=rep(c(50000,100000,200000,400000),10896))
  test <- rbind(test,data.frame(type_name="DEBIT", fraud=0, amount=5))
  out <- analyse(test)
  stopifnot(nrow(out)==5, abs(out$odds_ratio[2]-60*35139/(8320*65))<1e-5,
            all(out$low95<out$odds_ratio),all(out$high95>out$odds_ratio))
  print(out[2,], row.names=FALSE,digits=6)
  cat("PASS: type odds ratio, subset and synthetic amount fit.\n")
} else {
  out <- analyse(read_sample())
  print(out, row.names=FALSE, digits=6)
  dir.create("data/processed",recursive=TRUE,showWarnings=FALSE)
  write.csv(out,"data/processed/05_logistic.csv",row.names=FALSE)
  cat("Saved data/processed/05_logistic.csv\n")
}
