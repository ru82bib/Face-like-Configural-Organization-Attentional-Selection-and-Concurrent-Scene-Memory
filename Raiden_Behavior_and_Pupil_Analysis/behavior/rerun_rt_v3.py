from pathlib import Path
import hashlib, json
import pandas as pd
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests
from analyze_behavior import INST,W,BL

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'results_v2'; OUT=ROOT/'results_v3'; LEDGER=OLD/'behavior_trials.csv'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((OLD/'analysis_manifest.json').read_text())
assert sha(LEDGER)==manifest['outputs_sha256'][LEDGER.name]
ids=json.loads((ROOT/'data/ledger_receipt.json').read_text())['participants']
d=pd.read_csv(LEDGER,dtype={'participant':str}); assert len(d)==5760 and sorted(d.participant.unique())==ids
scores=[]; details=[]; support=[]; rows=[]
conditions={
 'encoding_hits': (d[(d.role=='target') & d.encoding_rt_status.eq('pass')], 'encoding_rt_ms', {'target': W['target']}),
 'recognition_correct': (d[d.recognition_correct.eq(1) & d.recognition_rt_status.eq('pass')], 'recognition_rt_ms', W),
 'recognition_all_choices': (d[d.recognition_rt_status.eq('pass')], 'recognition_rt_ms', W),
}
for ep,(z,col,contrasts) in conditions.items():
 c=z.groupby(['participant','session','cell'])[col].agg(rt='median',hits='size').reset_index()
 wanted=d[d.role.eq('target')] if ep=='encoding_hits' else d
 assert set(map(tuple,c[['participant','session','cell']].to_numpy()))==set(map(tuple,wanted[['participant','session','cell']].to_numpy()))
 assert c.groupby(['participant','cell']).size().eq(2).all() and c.hits.min()>=1
 assert c.hits.sum()==len(z)
 support.append(c.assign(endpoint=ep))
 for method in ('session_medians','pooled_median'):
  a=c.groupby(['participant','cell']).rt.mean() if method=='session_medians' else z.groupby(['participant','cell'])[col].median()
  b=a.unstack().reindex(ids); assert b.notna().all().all()
  details.append(b.reset_index().melt('participant',value_name='rt_ms').assign(endpoint=ep,method=method))
  for name,w in {**contrasts,**(BL if ep!='encoding_hits' and method=='session_medians' else {})}.items():
   family=('descriptive' if name in BL else 'encoding' if ep=='encoding_hits' else 'primary' if name in ('overall','interaction') else 'secondary')
   v=b[list(w)].dot(pd.Series(w)); assert v.notna().all() and len(v)==20
   tt=ttest_1samp(v.to_numpy(),0); ci=tt.confidence_interval()
   g=c[c.cell.isin(w)]
   rows.append(dict(endpoint=ep,method=method,contrast=name,family=family,n=len(v),trials=int(g.hits.sum()),min_session_count=int(g.hits.min()),estimate=v.mean(),low=ci.low,high=ci.high,p=tt.pvalue if family!='descriptive' else float('nan')))
   scores.append(v.rename('difference_ms').reset_index().assign(endpoint=ep,method=method,contrast=name))
r=pd.DataFrame(rows); r['p_holm']=float('nan')
for _,ix in r[r.family!='descriptive'].groupby(['endpoint','method','family']).groups.items(): r.loc[ix,'p_holm']=multipletests(r.loc[ix,'p'],method='holm')[1]
assert r.n.eq(20).all()
OUT.mkdir(mode=0o700)
for file,x in [('rt_contrasts.csv',r),('rt_participant_contrasts.csv',pd.concat(scores)),('rt_participant_cells.csv',pd.concat(details)),('rt_session_support.csv',pd.concat(support))]: x.to_csv(OUT/file,index=False)
receipt=dict(participants=ids,ledger_sha256=sha(LEDGER),plan_sha256=sha(ROOT/'analysis_plan_v3_all_participants.md'),code_sha256=sha(Path(__file__)),outputs={p.name:sha(p) for p in sorted(OUT.iterdir())})
(OUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(r.round(5).to_string(index=False)); print(pd.concat(details).groupby(['endpoint','method','cell']).rt_ms.mean().round(3).to_string())
