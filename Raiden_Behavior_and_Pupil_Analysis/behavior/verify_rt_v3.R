f <- function(x) read.csv(x,colClasses=c(participant='character'))
d <- f('results_v2/behavior_trials.csv'); ids <- sprintf('S%02d',1:20); stopifnot(identical(sort(unique(d$participant)),ids))
r <- read.csv('results_v3/rt_contrasts.csv'); p <- f('results_v3/rt_participant_contrasts.csv'); s <- f('results_v3/rt_session_support.csv');
w <- list(overall=c(FT=.5,NT=-.5,FD=.5,ND=-.5), interaction=c(FT=1,NT=-1,FD=-1,ND=1), target=c(FT=1,NT=-1), distractor=c(FD=1,ND=-1), FT_vs_no_item=c(FT=1,BF=-1), FD_vs_no_item=c(FD=1,BN=-1), NT_vs_no_item=c(NT=1,BN=-1), ND_vs_no_item=c(ND=1,BF=-1), face_vs_no_item=c(FT=.5,FD=.5,BF=-.5,BN=-.5), nonface_vs_no_item=c(NT=.5,ND=.5,BF=-.5,BN=-.5), no_item_pooled=c(BF=.5,BN=.5))
check <- function(x,y) stopifnot(isTRUE(all.equal(unname(x),unname(y),tolerance=1e-8)))
for(ep in unique(r$endpoint)){
  z <- if(ep=='encoding_hits') transform(d[d$role=='target' & d$encoding_press==1 & d$encoding_rt_status=='pass',],rt=encoding_rt_ms) else transform(d[d$recognition_rt_status=='pass' & (ep=='recognition_all_choices' | d$recognition_correct==1),],rt=recognition_rt_ms)
  y <- s[s$endpoint==ep,]; k <- function(a) paste(a$participant,a$session,a$cell); h <- split(z$rt,k(z)); check(unname(lengths(h))[match(k(y),names(h))],y$hits); check(unname(sapply(h,median))[match(k(y),names(h))],y$rt)
  for(i in which(r$endpoint==ep)){
    a <- r[i,]; v <- w[[a$contrast]]; j <- p[p$endpoint==ep & p$method==a$method & p$contrast==a$contrast,]; zz<-z[z$cell%in%names(v),]
    result <- sapply(ids,function(id){
      dat <- zz[zz$participant==id,]; vals <- sapply(names(v),function(cell){x<-dat[dat$cell==cell,]; stopifnot(length(unique(x$session))==2); if(a$method=='session_medians')mean(tapply(x$rt,x$session,median)) else median(x$rt)}); sum(vals*v)
    }); stopifnot(identical(sort(j$participant),ids),a$n==20,a$trials==nrow(zz),a$min_session_count==min(lengths(split(zz$rt,k(zz))))); check(result[j$participant],j$difference_ms)
    tt <- t.test(result); check(c(mean(result),as.numeric(tt$conf.int)),c(a$estimate,a$low,a$high)); if(a$family!='descriptive') check(tt$p.value,a$p)
  }
}
for(j in split(seq_len(nrow(r)),paste(r$endpoint,r$method,r$family))) if(any(is.finite(r$p[j]))) check(p.adjust(r$p[j],'holm'),r$p_holm[j]);
cat(sprintf('Independent R PASS: %d N=20 contrasts; checked participant contrasts, all session counts/medians, intervals, and Holm adjustments.\n',nrow(r)))
