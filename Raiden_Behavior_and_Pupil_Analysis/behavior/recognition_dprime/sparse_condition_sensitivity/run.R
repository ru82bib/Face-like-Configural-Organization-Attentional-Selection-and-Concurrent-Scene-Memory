# Read-only input. Compare literal valid-choice support, then two exploratory
# definitions based on the 3–4 *correct* choices discussed in the thread.
# Retain the original d-prime scores and Holm family; do not change the main analysis.
f <- function(path) read.csv(path, colClasses=c(participant='character'), check.names=FALSE)
d <- f('../../results_v2/behavior_trials.csv'); w <- f('../participant_dprime_wide.csv')
ids <- sprintf('S%02d',1:20); cells <- c('FT','NT','FD','ND','BF','BN')
stopifnot(nrow(d)==5760, identical(sort(unique(d$participant)),ids), identical(sort(w$participant),ids))
d$valid <- d$recognition_key %in% 1:4 & !is.na(d$recognition_correct)
stopifnot(all(d$valid), all(d$recognition_rt_status=='pass'), !anyDuplicated(d[c('participant','session','recognition_trial')]))
valid <- aggregate(valid~participant+session+cell,d,sum)
h <- aggregate(recognition_correct~participant+session+cell,d,sum)
stopifnot(nrow(valid)==240, all(valid$valid==24), all(table(valid$participant,valid$cell)==2))
pooled <- aggregate(recognition_correct~participant+cell,d,sum)
small <- subset(h,recognition_correct<5)
bad <- read.csv('../../extreme_trial_audit/Raiden_Sparse_Session_Trial_Numbers.csv')
key <- function(p,s,c,n) paste(p,s,c,n,sep=':')
bad <- subset(bad,phase=='recognition'); stopifnot(setequal(key(small$participant,small$session,small$cell,small$recognition_correct),key(bad$participant_id,bad$session,bad$condition,bad$eligible)))
mask <- list(fewer_than_5_valid_choices=unique(valid$participant[valid$valid<5]), fewer_than_5_correct_in_target_session=sort(unique(small$participant[small$cell%in%c('FT','NT')])), fewer_than_5_correct_in_any_condition_session=sort(unique(small$participant)))
pairs <- combn(cells,2,simplify=FALSE)
y <- do.call(rbind,lapply(names(mask),function(rule){
  excluded<-mask[[rule]]; x<-w[!w$participant%in%excluded,]; z<-do.call(rbind,lapply(pairs,function(k){
    g<-x[[k[1]]]-x[[k[2]]]; t<-t.test(g);
    data.frame(rule=rule,excluded=paste(excluded,collapse=';'),n=nrow(x),first=k[1],second=k[2],estimate=mean(g),low=t$conf.int[1],high=t$conf.int[2],p_raw=t$p.value)
  })); z$p_holm<-p.adjust(z$p_raw,'holm'); z
}))
stopifnot(nrow(y)==45, !file.exists('pairwise_sensitivity.csv'))
write.csv(y,'pairwise_sensitivity.csv',row.names=FALSE); print(subset(y,first=='FT' & second=='NT'), row.names=FALSE)
cat(sprintf('All %d participant-session-condition cells have 24 valid choices. Min correct across both sessions in a condition: %d (any condition), %d (target conditions).\n',nrow(valid),min(pooled$recognition_correct),min(pooled$recognition_correct[pooled$cell%in%c('FT','NT')])))
print(small)
