# Independent R implementation; fit, summarize and compare with Python if present.
# Usage: Rscript analyze_pupil.R [behavior_dir] [feature_dir] [output_dir]
arg <- commandArgs(trailingOnly=TRUE)
file_arg <- grep('^--file=',commandArgs(),value=TRUE)
here <- dirname(normalizePath(sub('^--file=','',file_arg)))
bdir <- if(length(arg)>=1) arg[1] else file.path(here,'../behavior/data')
fdir <- if(length(arg)>=2) arg[2] else file.path(here,'data')
out <- if(length(arg)>=3) arg[3] else file.path(here,'../pupil_rerun')
dir.create(out,showWarnings=FALSE,recursive=TRUE)
file_f <- file.path(fdir,'blinded_pupil_features.csv')
file_b <- file.path(bdir,'behavior_trials.csv')
rec <- jsonlite::fromJSON(file.path(fdir,'blinded_receipt.json'))
h <- function(f) digest::digest(file=f,algo='sha256')
portable <- file.path(bdir,'ledger_receipt.json')
expected <- if(file.exists(portable)) jsonlite::fromJSON(portable)$ledger_sha256 else jsonlite::fromJSON(file.path(bdir,'analysis_manifest.json'))$outputs_sha256$behavior_trials.csv
stopifnot(h(file_f)==rec$features_sha256,h(file.path(here,'analysis_plan.md'))==rec$plan_sha256,h(file_b)==expected)
read <- function(f) read.csv(f,colClasses=c(participant='character'))
p <- read(file_f); b <- read(file_b); key <- c('participant','session','trial')
stopifnot(nrow(p)==5760,nrow(b)==5760,!anyDuplicated(p[key]),!anyDuplicated(b[key]),!anyDuplicated(b[c(key[1:2],'recognition_trial')]))
# The released ledger carries the verified correct position, not option identities.
stopifnot(all(b$correct_key %in% 1:4), all(b$recognition_key %in% 1:4),all(b$recognition_correct==(b$recognition_key==b$correct_key)))
if(all(paste0('option',1:4) %in% names(b))) {
  opts <- as.matrix(b[paste0('option',1:4)])
  stopifnot(all(rowSums(opts==b$image)==1),all(opts[cbind(seq_len(nrow(b)),b$correct_key)]==b$image))
}
b$cell_b <- b$cell
x <- merge(p,b[c(key,'cell_b','image','correct_key','recognition_correct','previous_any')],by=key,sort=TRUE)
stopifnot(nrow(x)==5760,all(x$cell==x$cell_b),sum(x$strict)==4662,sum(x$display_contained)==4296,sum(x$recognition_correct)==2560)
x$block <- interaction(x$participant,x$session,drop=TRUE); x$order24 <- (x$trial-36.5)/24
cells <- c('FT','NT','FD','ND','BF','BN')
for(v in c('response_pct','log_pre')) {
  # Verify the Python outcome-blind scale independently, not after subset selection.
  j <- x$strict==1; raw <- if(v=='response_pct') 100*(x$post_mean[j]/x$pre_mean[j]-1) else log(x$pre_mean[j]); group <- interaction(x$block[j],x$cell[j],drop=TRUE)
  ctr <- raw-ave(raw,group,FUN=mean); sc <- sqrt(sum(ctr^2)/(length(raw)-nlevels(group)))
  stopifnot(abs(sc-rec$scales[[paste0(v,'_sd')]])<1e-10,max(abs(ctr/sc-x[[paste0(v,'_z')]][j]))<1e-10)
}
# R glm.fit and weighted-information sandwich, independent of statsmodels.
fit <- function(d,by_cell=FALSE,two_way=FALSE) {
  d$block <- droplevels(d$block)
  stopifnot(all(tapply(d$recognition_correct,d$block,function(y)length(unique(y)))==2))
  A <- cbind(model.matrix(~0+block,d),sapply(cells[1:4],function(c)as.numeric(d$cell==c)),log_pre_z=d$log_pre_z,order24=d$order24,model.matrix(~factor(correct_key,levels=1:4),d)[,-1,drop=FALSE])
  end <- if(by_cell) sapply(cells,function(c)d$response_pct_z*(d$cell==c)) else cbind(pooled=d$response_pct_z)
  X <- cbind(A,end); y <- d$recognition_correct; n <- nrow(X); k <- ncol(X); G <- length(unique(d$participant)); stopifnot(G==20,qr(X)$rank==k)
  fit <- glm.fit(X,y,family=binomial(),control=glm.control(epsilon=1e-13,maxit=100))
  mu <- fit$fitted.values; beta <- fit$coefficients; score <- X*(y-mu); stopifnot(fit$converged,!fit$boundary,fit$rank==k,max(abs(beta))<15,max(abs(colSums(score)))<1e-5)
  bread <- solve(crossprod(X,X*(mu*(1-mu))))
  meat <- function(id) {
    sc <- rowsum(score,id,reorder=FALSE); g <- nrow(sc)
    (g/(g-1))*((n-1)/(n-k))*crossprod(sc)
  }
  Mp <- meat(d$participant); covs <- list(participant=bread%*%Mp%*%bread)
  if(two_way) covs$participant_image <- bread%*%(Mp+meat(d$image)-meat(interaction(d$participant,d$image,drop=TRUE)))%*%bread
  I <- diag(k); C <- if(by_cell) { b <- I[(k-5):k,]; rownames(b)<-cells; rbind(b,FT_minus_NT=b[1,]-b[2,],FD_minus_ND=b[3,]-b[4,]) } else rbind(pooled=I[k,],prestimulus=I[nlevels(d$block)+5,])
  ans <- do.call(rbind,lapply(names(covs),function(label){
    V <- covs[[label]]; est <- c(C%*%beta); se <- sqrt(diag(C%*%V%*%t(C))); stopifnot(all(is.finite(se)),all(se>0))
    q <- qt(.975,G-1); t <- est/se
    result <- data.frame(clustering=label,term=rownames(C),beta=est,se=se,odds_ratio=exp(est),low=exp(est-q*se),high=exp(est+q*se),stat=t,df_num=1,p_raw=2*pt(-abs(t),G-1),row.names=NULL)
    if(by_cell) {
      L <- sweep(C[cells[1:5],],2,C['BN',]); b <- L%*%beta; V5 <- L%*%V%*%t(L); stopifnot(min(eigen(V5,symmetric=TRUE,only.values=TRUE)$values)>0)
      F5 <- drop(t(b)%*%solve(V5,b))/5
      result <- rbind(result,data.frame(clustering=label,term='heterogeneity',beta=NA,se=NA,odds_ratio=NA,low=NA,high=NA,stat=F5,df_num=5,p_raw=pf(F5,5,G-1,lower.tail=FALSE)))
    }
    result
  }))
  transform(ans,n=n,participants=G,sessions=nlevels(d$block),df_den=G-1)
}

masks <- list(strict=x$strict==1,display_contained=x$display_contained==1,fresh_background=x$strict==1 & tolower(x$previous_any)=='false')
results <- do.call(rbind,lapply(names(masks),function(mask){
  d <- x[masks[[mask]],]; transform(rbind(fit(d,FALSE,mask=='strict'),fit(d,TRUE,mask=='strict')),mask=mask)
}))
results$family <- ifelse(results$term %in% c('pooled','heterogeneity'),'global_2',ifelse(results$term %in% cells,'simple_6',ifelse(grepl('_minus_',results$term),'direct_2','diagnostic_1')))
results$p_holm <- ave(results$p_raw,results$mask,results$clustering,results$family,FUN=function(z)p.adjust(z,'holm'))
stopifnot(nrow(results)==44)
write.csv(results,file.path(out,'model_results_R.csv'),row.names=FALSE,na='')

summary <- do.call(rbind,lapply(cells,function(c){
  a <- x[x$cell==c,]; z <- a[a$strict==1,]; sm <- aggregate(cbind(pre_relative,post_relative,response_pct)~participant+session,z,mean); pm <- aggregate(cbind(pre_relative,post_relative,response_pct)~participant,sm,mean)
  data.frame(cell=c,assigned=nrow(a),strict=nrow(z),display_contained=sum(z$display_contained),participants=nrow(pm),sessions=nrow(sm),accuracy_retained=mean(z$recognition_correct),accuracy_not_retained=mean(a$recognition_correct[a$strict==0]),min_trials_per_eligible_session=min(table(interaction(z$participant,z$session,drop=TRUE))),t(colMeans(pm[-1])))
}))
write.csv(summary,file.path(out,'condition_support_R.csv'),row.names=FALSE)
py <- file.path(out,'model_results_python.csv')
if(file.exists(py)) {
  q <- read.csv(py); id <- c('mask','clustering','term','family'); y <- merge(results,q,by=id,suffixes=c('_r','_py'))
  stopifnot(nrow(y)==44); err <- sapply(setdiff(names(results),id),function(k){a<-y[[paste0(k,'_r')]]; b<-y[[paste0(k,'_py')]];stopifnot(identical(is.na(a),is.na(b)));max(abs(a-b),na.rm=TRUE)})
  sm <- merge(summary,read.csv(file.path(out,'condition_support_python.csv')),by='cell',suffixes=c('_r','_py')); stopifnot(nrow(sm)==6)
  se <- sapply(setdiff(names(summary),'cell'),function(k)max(abs(sm[[paste0(k,'_r')]]-sm[[paste0(k,'_py')]])))
  stopifnot(max(err)<2e-6,max(se)<1e-10)
  receipt <- list(status='verified',models_rows=nrow(y),support_rows=nrow(sm),max_model_diff=max(err),max_support_diff=max(se),python_sha256=h(py),r_sha256=h(file.path(out,'model_results_R.csv')),python_support_sha256=h(file.path(out,'condition_support_python.csv')),r_support_sha256=h(file.path(out,'condition_support_R.csv')),feature_sha256=h(file_f),behavior_sha256=h(file_b),plan_sha256=h(file.path(here,'analysis_plan.md')))
  jsonlite::write_json(receipt,file.path(out,'verification.json'),auto_unbox=TRUE,pretty=TRUE,digits=16)
  print(receipt[c('status','models_rows','support_rows','max_model_diff','max_support_diff')])
}
