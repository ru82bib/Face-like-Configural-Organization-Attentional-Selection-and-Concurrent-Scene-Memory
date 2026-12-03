# Independent scoring from derived choice/correct-key pairs and numerical integration.
f <- function(path,...) read.csv(path, check.names=FALSE,...)
d <- f('../results_v2/behavior_trials.csv',colClasses=c(participant='character')); ids <- sort(unique(d$participant)); stopifnot(length(ids)==20,nrow(d)==5760)
cells <- c('FT','NT','FD','ND','BF','BN'); A <- U <- Hits <- matrix(NA_real_,20,6,dimnames=list(ids,cells))
inv <- function(pc) uniroot(function(d) integrate(function(t) dnorm(t,mean=d)*pnorm(t)^3,-Inf,Inf,rel.tol=1e-11)$value-pc, c(-10,10),tol=1e-11)$root
stopifnot(abs(inv(.25))<1e-9)
for(p in ids){
  x <- d[d$participant==p,]; cell <- x$cell; pos <- x$correct_key
  stopifnot(nrow(x)==288,all(x$recognition_key%in%1:4),all(table(cell)==48),all(table(cell,pos)==12))
  hits <- tapply(x$recognition_key==pos,cell,sum)[cells]; Hits[p,]<-hits; U[p,]<-hits/48; A[p,]<-sapply(hits/48,inv)
}
check <- function(x,y) stopifnot(isTRUE(all.equal(as.vector(x),as.vector(y),tolerance=1e-8)))
stopifnot(sum(Hits)==2560)
p <- f('participant_cell_scores.csv',colClasses=c(participant='character')); stopifnot(nrow(p)==120,!anyDuplicated(p[c('participant','cell')]),all(p$trials==48))
idx <- cbind(match(p$participant,ids),match(p$cell,cells)); check(p$correct,Hits[idx]); check(p$accuracy,U[idx]); check(p$dprime,A[idx])
for(x in c('A','U')) {v<-get(x); assign(x,cbind(v,Face=rowMeans(v[,c('FT','FD')]),`Non-face`=rowMeans(v[,c('NT','ND')]),`No item`=rowMeans(v[,c('BF','BN')])))}
cond <- f('condition_summary.csv'); cmp <- f('pairwise_comparisons.csv'); stopifnot(nrow(cond)==9,nrow(cmp)==18,all(cond$n==20),all(cmp$n==20),identical(cond$condition,colnames(A)))
for(i in seq_len(nrow(cond))){r<-cond[i,]; v<-A[,r$condition]; tt<-t.test(v); check(c(r$estimate,r$low,r$high,r$accuracy),c(mean(v),tt$conf.int,mean(U[,r$condition]))); if(r$condition%in%cells) check(c(r$p_raw,r$t,r$df),c(tt$p.value,tt$statistic,tt$parameter))}
check(cond$p_holm[1:6],p.adjust(cond$p_raw[1:6],'holm'))
for(j in split(seq_len(nrow(cmp)),cmp$family)){
  m<-cmp[j,]; k<-if(length(j)==15) cells else c('Face','Non-face','No item'); comb<-t(combn(k,2)); stopifnot(identical(m$first,comb[,1]),identical(m$second,comb[,2]));
  for(i in seq_len(nrow(m))){r<-m[i,]; d<-A[,r$first]-A[,r$second]; tt<-t.test(d); check(c(r$estimate,r$low,r$high,r$p_raw,r$t,r$df),c(mean(d),tt$conf.int,tt$p.value,tt$statistic,tt$parameter))}; check(m$p_holm,p.adjust(m$p_raw,'holm'))
}
cat('Independent R PASS: 5,760 derived trial rows; 120 participant-cell scores; six chance and 18 paired tests; 95% CIs and Holm adjustments.\n')
