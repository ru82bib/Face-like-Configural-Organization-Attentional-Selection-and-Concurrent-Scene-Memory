# Run in matched_baseline_accuracy/. Exploratory direct face-minus-non-face
# contrasts of the two same-session baseline effects, using all 20 participants.
p <- read.csv('../results_v2/participant_contrasts.csv',colClasses=c(participant='character'))
a <- read.csv('matched_accuracy.csv'); ids <- sprintf('S%02d',1:20)
names4 <- paste0(c('FT','NT','FD','ND'),'_vs_no_item')
p <- subset(p,endpoint=='accuracy' & variant=='descriptive_no_item' & contrast %in% names4)
stopifnot(nrow(p)==80,!anyDuplicated(p[c('participant','contrast')]),identical(sort(unique(p$participant)),ids))
z <- sapply(names4,function(x){s<-p[p$contrast==x,]; s$value[match(ids,s$participant)]})
stopifnot(all(is.finite(z)),isTRUE(all.equal(unname(colMeans(z)),a$difference)))
vec <- cbind(target=z[,1]-z[,2],distractor=z[,3]-z[,4])
y <- do.call(rbind,lapply(colnames(vec),function(k){x<-vec[,k]; t<-t.test(x); data.frame(role=k,n=length(x),difference_pp=mean(x),low=t$conf.int[1],high=t$conf.int[2],t=unname(t$statistic),df=unname(t$parameter),p_raw=t$p.value)}))
y$p_holm_2 <- p.adjust(y$p_raw,'holm'); y$p_holm_6_sensitivity <- tail(p.adjust(c(a$p_raw,y$p_raw),'holm'),2)
stopifnot(!file.exists('direct_face_nonface.csv'))
write.csv(y,'direct_face_nonface.csv',row.names=FALSE); print(y,digits=8,row.names=FALSE)
