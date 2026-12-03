# Exploratory comparison of the two historical RT masks only, not a deletion search.
# Run from the directory containing this script. The full N=20 remains primary.
read <- function(file, ...) read.csv(file, check.names=FALSE, ...)
D <- read('../participant_cell_scores.csv',colClasses=c(participant='character'))
H <- read('../../results_v3/rt_session_support.csv',colClasses=c(participant='character'))
C <- read('../pairwise_comparisons.csv'); C <- subset(C, family=='cell_pairs_15')
ids <- sprintf('S%02d',1:20); cells <- c('FT','NT','FD','ND','BF','BN')
stopifnot(nrow(D)==120,nrow(C)==15,all(D$trials==48),!anyDuplicated(D[c('participant','cell')]),identical(sort(unique(D$participant)),ids))
A <- xtabs(dprime~participant+cell,D)[ids,cells]
enc <- sort(unique(H$participant[H$endpoint=='encoding_hits' & H$hits<5 & H$cell %in% c('FT','NT')]))
rec <- sort(unique(H$participant[H$endpoint=='recognition_correct' & H$hits<5 & H$cell %in% c('FT','NT','FD','ND')]))
stopifnot(length(enc)==3,length(rec)==4)
mask <- list(full_cohort=character(), historical_encoding_rt=enc, historical_recognition_rt=rec)
Z <- do.call(rbind,lapply(names(mask),function(m){
  drop <- mask[[m]]; inc <- setdiff(ids,drop); z <- A[inc,,drop=FALSE]
  rows <- do.call(rbind,lapply(seq_len(nrow(C)),function(i){
    a <- C[i,]; v <- z[,a$first]-z[,a$second]; tt <- t.test(v)
    data.frame(sample=m,excluded=paste(drop,collapse=';'),n=length(v),first=a$first,second=a$second,first_mean=mean(z[,a$first]),second_mean=mean(z[,a$second]),difference=mean(v),ci_low=tt$conf.int[1],ci_high=tt$conf.int[2],p_raw=tt$p.value)
  })); rows$p_holm <- p.adjust(rows$p_raw,'holm'); rows
}))
f <- Z[Z$sample=='full_cohort',]; stopifnot(isTRUE(all.equal(f$difference,C$estimate)),isTRUE(all.equal(f$p_raw,C$p_raw)),isTRUE(all.equal(f$p_holm,C$p_holm)))
stopifnot(nrow(Z)==45)
if (file.exists('pairwise_sensitivity.csv')) stop('Refusing to overwrite audit')
write.csv(Z,'pairwise_sensitivity.csv',row.names=FALSE)
print(Z[Z$first=='FT' & Z$second=='NT',],row.names=FALSE)
