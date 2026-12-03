# User-requested exploratory tests of the four original descriptive contrasts.
# Retain all 20 participants and all accuracy trials. Do not modify the parent results.
options(stringsAsFactors=FALSE)
v <- '../results_v2'; f <- function(p,...) read.csv(file.path(v,p),...)
d <- f('behavior_trials.csv',colClasses=c(participant='character'))
prior <- f('no_item_descriptives.csv'); old <- f('cell_descriptives.csv')
ids <- sprintf('S%02d',1:20); base <- c(FT='BF',NT='BN',FD='BN',ND='BF')
stopifnot(nrow(d)==5760,identical(sort(unique(d$participant)),ids),!anyDuplicated(d[c('participant','session','recognition_trial')]), all(d$recognition_key%in%1:4), all(d$recognition_correct==(d$recognition_key==d$correct_key)))
stopifnot(all(d$instruction==ifelse(d$cell%in%c('FT','ND','BF'),'F','N')))
d$pc <- 100*d$recognition_correct
cell <- aggregate(pc~participant+session+cell,d,mean)
stopifnot(nrow(cell)==240,all(table(d$participant,d$cell)==48),all(table(d$participant,d$session)==72))
cmp <- function(c){
  a <- cell[cell$cell==c,c('participant','session','pc')]; b <- cell[cell$cell==base[[c]],c('participant','session','pc')]
  paired <- merge(a,b,by=c('participant','session')); stopifnot(nrow(paired)==40,identical(sort(unique(paired$participant)),ids),all(table(paired$participant)==2))
  person <- aggregate(cbind(pc.x,pc.y)~participant,paired,mean); z <- t.test(person$pc.x,person$pc.y,paired=TRUE)
  data.frame(condition=c,baseline=base[[c]],n=nrow(person),trials=1920,accuracy=mean(person$pc.x),baseline_accuracy=mean(person$pc.y),difference=mean(person$pc.x-person$pc.y),low=z$conf.int[1],high=z$conf.int[2],t=unname(z$statistic),df=unname(z$parameter),p_raw=z$p.value)
}
y <- do.call(rbind,lapply(names(base),cmp)); y$p_holm <- p.adjust(y$p_raw,'holm')
for(i in seq_len(nrow(y))){
  row <- y[i,]; p <- prior[prior$endpoint=='accuracy' & prior$contrast==paste0(row$condition,'_vs_no_item'),]; a <- old[old$endpoint=='accuracy'&old$cell==row$condition,]; b <- old[old$endpoint=='accuracy'&old$cell==row$baseline,];
  stopifnot(nrow(p)==1,isTRUE(all.equal(c(row$difference,row$low,row$high,row$accuracy,row$baseline_accuracy),c(p$estimate,p$low,p$high,a$estimate,b$estimate))))
}
stopifnot(!file.exists('matched_accuracy.csv')); write.csv(y,'matched_accuracy.csv',row.names=FALSE); print(y,digits=7,row.names=FALSE)
