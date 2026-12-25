# IntelliRisk | Retrospective single-split scan of Module 6 block counts.
# Run from repository root. Base R only. No database writes.
# The null redistributes the observed fraud labels uniformly across sampled
# transactions, fixing block sizes. It does not model linked transfers.
scan_blocks <- function(d, B=9999L) {
  stopifnot(!anyNA(d[c("block","n","fraud","start_step","end_step")]),
            all(d$block==seq_len(nrow(d))), all(d$start_step==24*d$block-23),
            all(d$end_step>=d$start_step),all(d$end_step<=24*d$block),
            all(d$n>=d$fraud),all(d$fraud>=0),all(d$n==floor(d$n)),
            all(d$fraud==floor(d$fraud)))
  complete <- d$end_step == d$block*24
  stopifnot(all(head(complete,-1)))
  b <- d[complete,]
  N <- sum(b$n)
  F <- sum(b$fraud)
  m <- nrow(b)
  if (m<6 || F==0 || F==N) stop("Need six full blocks and both classes.")
  # Require three complete blocks and 1,000 sampled transactions on each side.
  cut <- 3:(m-3)
  pre <- cumsum(b$n)[cut]
  keep <- pre>=1000 & N-pre>=1000
  cut <- cut[keep]
  pre <- pre[keep]
  if (!length(cut)) stop("Insufficient transaction volume for a split.")
  # Maximized binomial log likelihood, omitting constant terms.
  ll <- function(k,n) {
    p <- k/n
    k*log(pmax(p,1e-300)) + (n-k)*log(pmax(1-p,1e-300))
  }
  gain <- function(k,n) 2*(ll(k,n)+ll(F-k,N-n)-ll(F,N))
  f <- cumsum(b$fraud)[cut]
  score <- gain(f,pre)
  best <- which.max(score)
  # Repeat the entire boundary search on each simulated label allocation.
  set.seed(42)
  left <- rep(F,B)
  remaining <- N
  max_null <- numeric(B)
  for (i in seq_len(max(cut))) {
    draw <- rhyper(B,left,remaining-left,b$n[i])
    left <- left-draw
    remaining <- remaining-b$n[i]
    if (i %in% cut)
      max_null <- pmax(max_null,gain(F-left,N-remaining))
  }
  p <- (1+sum(max_null>=score[best]-1e-8))/(B+1)
  candidates <- data.frame(after_block=cut, after_step=b$end_step[cut],
    before_n=pre, before_fraud=f, before_pct=100*f/pre,
    after_n=N-pre, after_fraud=F-f, after_pct=100*(F-f)/(N-pre), LR=score)
  winner <- candidates[best,]
  winner$simulations <- B
  winner$scan_p <- p
  list(winner=winner, candidates=candidates, excluded=d[!complete,])
}

run <- function(d) {
  a <- scan_blocks(d)
  cat("Strongest candidate boundary (exploratory)\n")
  print(a$winner, row.names=FALSE,digits=6)
  cat("Partial blocks excluded from scan:",nrow(a$excluded),"\n")
  if (nrow(a$excluded)) print(a$excluded,row.names=FALSE)
  write.csv(a$candidates,"data/processed/07_candidates.csv",row.names=FALSE)
  write.csv(a$winner,"data/processed/07_change_point.csv",row.names=FALSE)
  dir.create("r/reports",showWarnings=FALSE,recursive=TRUE)
  pdf("r/reports/07_change_point.pdf",width=11,height=8)
  on.exit(dev.off())
  par(mfrow=c(2,1),mar=c(4,5,3,2),las=1,col.main="#183B56")
  b <- subset(d,end_step==block*24)
  w <- a$winner
  cols <- ifelse(b$block<=w$after_block,"#126E79","#B85221")
  plot(b$block,b$n,type="h",lwd=8,col=cols,ylim=c(0,max(b$n)*1.06),
       main="Sample volume by complete 24-step block",xlab="Block",ylab="Transactions")
  abline(v=w$after_block+.5,lty=2)
  label <- sprintf("Pooled fraud rates: %.3f%% before and %.3f%% after block %d",
                   w$before_pct,w$after_pct,w$after_block)
  plot(b$block,100*b$fraud/b$n,pch=19,col=cols,cex=1.2,
       main=label,xlab="Block",ylab="Fraud (%)",ylim=c(0,100*max(b$fraud/b$n,na.rm=TRUE)*1.1))
  abline(v=w$after_block+.5,lty=2)
  segments(c(1,w$after_block+.5),c(w$before_pct,w$after_pct),
           c(w$after_block+.5,nrow(b)),c(w$before_pct,w$after_pct),
           col=c("#126E79","#B85221"),lwd=2)
  mtext("Small blocks can produce extreme rates. The dashed line marks a candidate split.",side=1,line=2.8,cex=.8)
}

if ("--self-test" %in% commandArgs(trailingOnly=TRUE)) {
  d <- data.frame(block=1:9,start_step=24*(0:8)+1,end_step=c(24*(1:8),193),
                  n=c(rep(1000,8),4),fraud=c(rep(0,4),rep(25,4),4))
  s <- scan_blocks(d,999)
  stopifnot(s$winner$after_block==4,s$winner$before_pct==0,
            s$winner$after_pct==2.5,s$winner$scan_p<=.01,nrow(s$excluded)==1)
  cat("PASS: known rate change, zero events and partial block.\n")
} else run(read.csv("data/processed/06_blocks.csv"))
