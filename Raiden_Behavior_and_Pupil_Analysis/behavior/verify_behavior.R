# Independent analysis replay from the derived behavioral ledger.
options(stringsAsFactors=FALSE)
out <- 'results_v2'; f <- function(p,...) read.csv(p,check.names=FALSE,...)
d <- f(file.path(out,'behavior_trials.csv'),colClasses=c(participant='character')); tab <- f(file.path(out,'contrasts.csv'))
cohort <- data.frame(participant=sort(unique(d$participant)))
stopifnot(nrow(d)==5760, !anyDuplicated(d[c('participant','session','trial')]), nrow(cohort)==20)
stopifnot(all(d$recognition_correct==(d$correct_key==d$recognition_key)), all(table(d$participant,d$cell)==48), all(table(d$participant,d$session)==72))
W <- list(overall=c(FT=.5,NT=-.5,FD=.5,ND=-.5), interaction=c(FT=1,NT=-1,FD=-1,ND=1), target=c(FT=1,NT=-1), distractor=c(FD=1,ND=-1))
B <- list(FT_vs_no_item=c(FT=1,BF=-1), FD_vs_no_item=c(FD=1,BN=-1), NT_vs_no_item=c(NT=1,BN=-1), ND_vs_no_item=c(ND=1,BF=-1), face_vs_no_item=c(FT=.5,FD=.5,BF=-.5,BN=-.5), nonface_vs_no_item=c(NT=.5,ND=.5,BF=-.5,BN=-.5), no_item_pooled=c(BF=.5,BN=.5))
inst <- c(FT='F',ND='F',BF='F',NT='N',FD='N',BN='N'); tol <- 1e-8
as_b <- function(x) x=='True'
check <- function(x,y) stopifnot(isTRUE(all.equal(as.vector(x),as.vector(y),tolerance=tol,check.attributes=FALSE)))
# Reconstruct each participant's contributing sessions independently in loops.
score <- function(ep,var,w,nss,baseline=FALSE){
  z <- d
  if(var=='fresh') z <- z[!as_b(z$previous_any),]
  if(var=='no_restart_sessions') z <- z[!as_b(z$restart_session),]
  if(ep=='accuracy') { z$y <- 100*z$recognition_correct; stat <- mean }
  if(ep=='encoding_hit') { z <- z[z$role=='target',]; z$y <- 100*z$encoding_press; stat <- mean }
  if(ep=='encoding_rt') { z <- z[z$role=='target' & z$encoding_rt_status=='pass',]; z$y <- z$encoding_rt_ms; stat <- median; if(var=='deadline_500') z <- z[z$y<=500,] }
  if(ep=='recognition_rt'){ z <- z[z$recognition_rt_status=='pass' & (var=='all_choices' | z$recognition_correct==1),]; z$y <- z$recognition_rt_ms; stat <- median }
  z <- z[is.finite(z$y),]; mat <- matrix(NA_real_,nrow(cohort),length(w),dimnames=list(cohort$participant,names(w))); n <- setNames(rep(0,nrow(cohort)),cohort$participant)
  for(p in cohort$participant){
    h <- z[z$participant==p,]; estimates <- lapply(1:4,function(s){
      ys <- setNames(lapply(names(w),function(cc) h$y[h$session==s & h$cell==cc]),names(w)); cts <- lengths(ys); yes <- cts>=5;
      if(baseline && any(yes)){ ii <- unique(inst[names(yes)[yes]]); stopifnot(length(ii)==1); if(!all(yes[inst[names(yes)]==ii])) yes[] <- FALSE }
      list(val=vapply(ys[yes],stat,numeric(1)),n=cts[yes])
    });
    xs <- lapply(names(w),function(cc) {v <- unlist(lapply(estimates,function(l) l$val[cc]),use.names=FALSE); v <- v[is.finite(v)]; if(length(v)>=nss) mean(v) else NA_real_});
    if(all(is.finite(unlist(xs)))) {mat[p,] <- unlist(xs); n[p] <- sum(lengths(list()))+sum(unlist(lapply(estimates, `[[`,'n')))}
  }
  ok <- complete.cases(mat); list(scores=drop(mat[ok,,drop=FALSE]%*%w),n=sum(ok),trials=sum(n[ok]),cells=colMeans(mat[ok,,drop=FALSE]))
}
for(i in seq_len(nrow(tab))){
  x <- tab[i,]; a <- score(x$endpoint,x$variant,W[[x$contrast]],if(x$variant=='primary') 2 else 1); tt <- t.test(a$scores);
  check(c(a$n,a$trials,mean(a$scores),tt$conf.int),unlist(x[c('n','trials','estimate','low','high')],use.names=FALSE)); if(is.finite(x$p)) check(tt$p.value,x$p)
}
for(idx in split(seq_len(nrow(tab)),paste(tab$variant,tab$family))){
  if(any(is.finite(tab$p[idx]))) check(p.adjust(tab$p[idx],'holm'),tab$p_holm[idx]);
}
base <- f(file.path(out,'no_item_descriptives.csv'))
for(i in seq_len(nrow(base))){x<-base[i,]; a<-score(x$endpoint,'primary',B[[x$contrast]],2,TRUE); tt<-t.test(a$scores); check(c(a$n,a$trials,mean(a$scores),tt$conf.int),unlist(x[c('n','trials','estimate','low','high')],use.names=FALSE))}
# FWL verification via iterative removal of participant then item means, rather than Python's pivoted QR.
a <- d; a$cell <- factor(a$cell,levels=c('FT','ND','BF','NT','FD','BN')); X <- model.matrix(~cell+factor(session)+factor(correct_key), a)[,-1]; V <- cbind(X,100*a$recognition_correct); P <- factor(a$participant); I <- factor(a$image);
demean <- function(v,g){ sums <- rowsum(v,g,reorder=TRUE); div <- as.integer(table(g)); v-(sums/div)[as.integer(g),,drop=FALSE] }
for(i in 1:1000){ nextV<-demean(demean(V,P),I); delta<-max(abs(nextV-V)); V<-nextV; if(delta<1e-12)break }; stopifnot(delta<1e-12)
J <- ncol(X); xx <- V[,1:J]; fit <- lm.fit(xx,V[,J+1]); bread<-solve(crossprod(xx)); m<-xx*fit$residuals; N<-nrow(a); K<-1168+J
meat <- function(g){ ag<-rowsum(m,g); G<-nrow(ag); G/(G-1)*(N-1)/(N-K)*crossprod(ag) }
vc<-bread%*%(meat(P)+meat(I)-meat(interaction(P,I,drop=TRUE)))%*%bread
item<-f(file.path(out,'item_order_sensitivity.csv'))
for(i in seq_len(nrow(item))){ x<-item[i,]; w<-W[[x$contrast]]; v<-numeric(J); for(j in seq_len(J)){ k<-sub('^cell','',colnames(X)[j]); if(k%in%names(w))v[j]<-w[k] }; mu<-sum(v*fit$coefficients); se<-sqrt(drop(t(v)%*%vc%*%v)); check(c(mu,se,2*pt(-abs(mu/se),19)),c(x$estimate,x$se,x$p)) }
# Additional, post-plan decomposition: explicitly hold support fixed for the timing/selection filters.
rows <- list(); n0 <- 0
for(ep in c('encoding_rt','recognition_rt','accuracy')){
  w <- if(ep=='encoding_rt') W$target else W$overall; variant<-if(ep=='encoding_rt')'deadline_500' else if(ep=='recognition_rt')'all_choices' else 'primary'
  prim<-score(ep,'primary',w,2); ag<-score(ep,variant,w,2); same<-intersect(names(prim$scores),names(ag$scores));
  for(flag in c('primary','same_participant_sensitivity','relax_session_only')){
    n0<-n0+1L; if(flag=='primary'){val<-prim$scores; cells<-prim$cells} else if(flag=='same_participant_sensitivity'){val<-ag$scores[same]; cells<-NA_real_} else {val<-score(ep,'primary',w,1)$scores; cells<-NA_real_}; tt<-t.test(val); rows[[n0]]<-data.frame(endpoint=ep,check=flag,n=length(val),estimate=mean(val),low=tt$conf.int[1],high=tt$conf.int[2],p=tt$p.value,cell_levels=if(flag=='primary')paste(names(cells),round(cells,3),collapse='; ') else '')
  }
}
write.csv(do.call(rbind,rows),'support_diagnostics.csv',row.names=FALSE)
cat(sprintf('Independent R PASS: 5,760 derived trial rows and two RT endpoints replayed; %d contrasts, Holm families, %d no-item results, and 4 item-adjusted covariance contrasts verified.\n',nrow(tab),nrow(base)))
