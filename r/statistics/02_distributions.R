# IntelliRisk | Phase 2, module 2. Run from the project root.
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

# Compare upper-tail rules on the same sample. Descriptive only, no model fitting.
cutoff <- function(x) {
  q <- quantile(x, c(.25, .75), names = FALSE)
  q[2] + 1.5 * diff(q)
}
score <- function(flag, y) {
  tp <- sum(flag & y == 1)
  c(flagged = sum(flag), true_pos = tp, false_pos = sum(flag) - tp,
    missed = sum(y) - tp,
    precision_pct = if (any(flag)) 100 * tp / sum(flag) else NA_real_,
    recall_pct = if (sum(y)) 100 * tp / sum(y) else NA_real_)
}
analyse <- function(d) {
  stopifnot(nrow(d)>0, !anyNA(d), all(is.finite(d$amount)), all(d$amount>=0),
            all(d$fraud %in% 0:1))
  x <- d$amount
  groups <- split(d, d$type_name)
  global <- x > cutoff(x)
  local <- x > ave(x, d$type_name, FUN = cutoff)
  metrics <- rbind(overall_cutoff = score(global,d$fraud),
                   type_cutoffs = score(local,d$fraud))
  details <- do.call(rbind, lapply(groups, function(g) {
    a <- g$amount
    c(n = length(a), median = median(a), p95 = unname(quantile(a,.95)),
      p99 = unname(quantile(a,.99)), upper = cutoff(a),
      global_flags = sum(a > cutoff(x)), score(a > cutoff(a),g$fraud))
  }))
  list(metrics = metrics, details = details, global = global, local = local)
}

plots <- function(d, result) {
  dir.create("r/reports", recursive = TRUE, showWarnings = FALSE)
  pdf("r/reports/02_distributions.pdf", width=10, height=7)
  on.exit(dev.off())
  par(mar=c(5,5,5,2), las=1, col.main="#163454", font.main=2)
  z <- log10(1 + d$amount)
  tick <- function() axis(1, at=0:8, labels=c("0","9","99","999","10k","100k","1M","10M","100M"))
  hist(z, breaks=seq(0, max(8,ceiling(max(z))), by=.1), xaxt="n",
       main="PaySim | Transaction amounts", xlab="Amount on a log10(1 + amount) scale",
       ylab="Transactions", col="#479B9A", border="white")
  tick()
  abline(v=log10(1+c(median(d$amount),mean(d$amount),cutoff(d$amount))),
         lty=c(1,2,3), lwd=2, col=c("#183B66","#B35413","#992A4A"))
  legend("topleft",c("Median","Mean","Overall upper cutoff"),lwd=2,lty=1:3,
         col=c("#183B66","#B35413","#992A4A"),bty="n")
  # Empirical CDF: at each amount, the fraction of that type at or below it.
  groups <- split(z, d$type_name)
  cols <- rep(c("#257768","#B75012","#77569A","#0066A2","#A42442"), length.out=length(groups))
  plot(0,type="n",xlim=c(0,max(8,max(z))),ylim=c(0,1),xaxt="n",
       xlab="Amount on a log10(1 + amount) scale", ylab="Cumulative proportion",
       main="How much of each transaction type falls below a given amount?")
  tick()
  abline(h=.5,lty=3,col="grey50")
  for (i in seq_along(groups)) {
    grid_x <- seq(0,max(8,max(z)),length.out=1500)
    lines(grid_x,ecdf(groups[[i]])(grid_x),col=cols[i],lwd=2)
  }
  legend("topleft",names(groups),col=cols,lwd=2,bty="n")
  m <- result$metrics
  par(mfrow=c(1,2),mar=c(5,4,5,1))
  for (k in c("precision_pct","recall_pct")) {
    v <- m[,k]
    mid <- barplot(ifelse(is.na(v),0,v),names.arg=c("Overall","By type"),
      main=if(k=="precision_pct") "Precision (%)" else "Recall (%)",
      ylim=c(0,max(1,v,na.rm=TRUE)*1.25),col=c("#183B66","#257768"),border=NA)
    text(mid,ifelse(is.na(v),0,v),ifelse(is.na(v),"Undefined",sprintf("%.2f%%",v)),pos=3)
    mtext("In-sample comparison of upper cutoffs",side=1,line=3,cex=.8)
  }
}

if ("--self-test" %in% commandArgs(trailingOnly=TRUE)) {
  test <- data.frame(amount=c(1:4,100,101:105), type_name=rep(c("A","B"),each=5),
                     fraud=c(0,0,0,0,1,0,0,0,0,0))
  r <- analyse(test)
  stopifnot(cutoff(1:5)==7, sum(r$global)==0, sum(r$local)==1,
            r$metrics[2,"true_pos"]==1, is.na(r$metrics[1,"precision_pct"]))
  cat("PASS: distribution and cutoff tests.\n")
} else {
  d <- read_sample()
  r <- analyse(d)
  cat("Upper-tail rules on this sample only\n")
  print(round(r$metrics,3))
  print(round(r$details,3))
  dir.create("data/processed", recursive=TRUE, showWarnings=FALSE)
  write.csv(r$details, "data/processed/02_by_type.csv")
  write.csv(r$metrics, "data/processed/02_cutoffs.csv")
  plots(d,r)
  cat("Saved r/reports/02_distributions.pdf and two CSV summaries in data/processed/\n")
}
