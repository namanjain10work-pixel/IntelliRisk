# IntelliRisk | Phase 2, module 6. Run from the project root.
# Requires base R and the PostgreSQL client already used for the import.
read_sample <- function() {
  path <- tempfile(fileext = ".csv")
  on.exit(unlink(path))
  query <- paste(
    "COPY (SELECT t.step, t.origin_account_id AS src, t.destination_account_id AS dst, t.actual_is_fraud::int AS fraud",
    "FROM public.transactions t",
    "WHERE t.dataset_key = 'ealaxi/paysim1-v1') TO STDOUT WITH CSV HEADER"
  )
  # psql prompts on the terminal. No password appears in the command or file.
  status <- system2("psql", c("-X", "-q", "-W", "-v", "ON_ERROR_STOP=1",
    "-h", "localhost", "-U", "intellirisk_user", "-d", "intellirisk",
    "-c", shQuote(query)), stdout = path)
  if (status != 0) stop("PostgreSQL query failed. Check the terminal error.")
  read.csv(path, colClasses = c("integer","character","character","integer"))
}

# Sample descriptions only. These summaries include future events and labels:
# do not join them to individual transactions as predictive features.
analyse <- function(d) {
  stopifnot(nrow(d)>0, !anyNA(d), all(d$step>=1), all(d$fraud %in% 0:1))
  ids <- unique(c(d$src,d$dst))
  sent <- tabulate(match(d$src,ids), length(ids))
  received <- tabulate(match(d$dst,ids), length(ids))
  # A self-transfer has both roles but is one transaction.
  same <- d$src==d$dst
  events <- sent + received - tabulate(match(d$src[same],ids),length(ids))
  role <- ifelse(sent==0,"receiver_only",ifelse(received==0,"sender_only","both"))
  segment <- data.frame(role, one=as.integer(events==1), repeat_obs=as.integer(events>=2),
                        sent, received)
  groups <- aggregate(. ~ role,segment,sum)
  stopifnot(sum(groups$one+groups$repeat_obs)==length(ids),
            sum(groups$sent)==nrow(d),sum(groups$received)==nrow(d))
  # PaySim steps are simulation hours. Include gaps, leaving empty rates undefined.
  steps <- seq_len(max(d$step))
  hourly <- data.frame(step=steps, n=tabulate(d$step,length(steps)),
                       fraud=tabulate(d$step[d$fraud==1],length(steps)))
  hourly$block <- 1L+(steps-1L)%/%24L
  blocks <- aggregate(cbind(n,fraud) ~ block,hourly,sum)
  blocks$start_step <- 24*(blocks$block-1)+1
  blocks$end_step <- pmin(24*blocks$block,max(steps))
  rate <- function(k,n) ifelse(n>0,100*k/n,NA_real_)
  hourly$rate_pct <- rate(hourly$fraud,hourly$n)
  blocks$rate_pct <- rate(blocks$fraud,blocks$n)
  stopifnot(sum(blocks$n)==nrow(d), sum(blocks$fraud)==sum(d$fraud))
  list(roles=groups, hourly=hourly, blocks=blocks)
}

if ("--self-test" %in% commandArgs(trailingOnly=TRUE)) {
  test <- data.frame(step=c(1,24,25,49), src=c("A","A","B","C"),
                     dst=c("B","D","D","C"),fraud=c(0,1,0,1))
  a <- analyse(test)
  stopifnot(sum(a$roles$one)==1, sum(a$roles$repeat_obs)==3,
            is.na(a$hourly$rate_pct[2]), all(a$blocks$n==c(2,1,1)),
            a$blocks$rate_pct[1]==50, tail(a$blocks$end_step,1)==49)
  cat("PASS: account roles, self-transfer, missing steps and block boundaries.\n")
} else {
  a <- analyse(read_sample())
  dir.create("data/processed", recursive=TRUE,showWarnings=FALSE)
  for (key in names(a)) write.csv(a[[key]],paste0("data/processed/06_",key,".csv"),row.names=FALSE)
  total <- sum(a$roles$one+a$roles$repeat_obs)
  cat("Accounts:",total,"| Observed once:",sum(a$roles$one),
      "| Repeated:",sum(a$roles$repeat_obs),"\n")
  print(a$roles,row.names=FALSE)
  cat("Transactions:",sum(a$blocks$n),"| Fraud:",sum(a$blocks$fraud),
      "| Empty steps:",sum(a$hourly$n==0),"\n")
  cat("Consecutive 24-step blocks (last may be partial)\n")
  print(a$blocks,row.names=FALSE,digits=5)
}
