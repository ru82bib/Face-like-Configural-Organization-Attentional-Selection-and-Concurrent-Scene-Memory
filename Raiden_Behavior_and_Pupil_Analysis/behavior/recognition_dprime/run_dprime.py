from pathlib import Path
from itertools import combinations
import hashlib, json
import numpy as np
import pandas as pd
from scipy.special import roots_hermitenorm, ndtr
from scipy.optimize import brentq
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

O=Path(__file__).resolve().parent; P=O.parent; SRC=P/'results_v2/behavior_trials.csv'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((SRC.parent/'analysis_manifest.json').read_text())
assert sha(SRC)==manifest['outputs_sha256'][SRC.name]
CELLS=['FT','NT','FD','ND','BF','BN']; POOLS={'Face':['FT','FD'],'Non-face':['NT','ND'],'No item':['BF','BN']}
ids=[f'S{i:02d}' for i in range(1,21)]; z,w=roots_hermitenorm(96); w/=w.sum()
def pc(x): return w@ndtr(z+x)**3
assert np.isclose(pc(0),.25,rtol=0,atol=1e-12) and pc(-1)<pc(0)<pc(1)
def inv(x):
    assert 0<x<1
    return brentq(lambda dp:pc(dp)-x,-12,12,xtol=1e-13)
assert abs(inv(.25))<1e-11 and abs(inv(pc(1.37))-1.37)<1e-11
raw=pd.read_csv(SRC,dtype={'participant':str}); k=['participant','session','trial']
assert len(raw)==5760 and sorted(raw.participant.unique())==ids and not raw.duplicated(k).any()
assert raw.recognition_key.isin([1,2,3,4]).all() and (raw.recognition_key.eq(raw.correct_key)==raw.recognition_correct).all()
assert raw.groupby(['participant','cell','session']).size().eq(24).all()
pos=raw.groupby(['participant','cell','correct_key']).size(); assert pos.eq(12).all() and len(pos)==20*6*4
scores=raw.groupby(['participant','cell']).recognition_correct.agg(correct='sum',trials='size').reset_index()
assert len(scores)==120 and scores.trials.eq(48).all() and scores.correct.sum()==2560
scores['accuracy']=scores.correct/scores.trials
lookup={x:inv(x) for x in sorted(scores.accuracy.unique())}; scores['dprime']=scores.accuracy.map(lookup)
a=scores.pivot(index='participant',columns='cell',values='dprime').reindex(index=ids,columns=CELLS)
u=scores.pivot(index='participant',columns='cell',values='accuracy').reindex(index=ids,columns=CELLS)
assert a.notna().all().all()
for p,cc in POOLS.items(): a[p]=a[cc].mean(axis=1); u[p]=u[cc].mean(axis=1)
def test(x):
    t=ttest_1samp(x,0); ci=t.confidence_interval(); return dict(n=len(x),estimate=x.mean(),low=ci.low,high=ci.high,t=t.statistic,df=t.df,p_raw=t.pvalue)
cond=[]; pairs=[]
for c in a:
    row=dict(condition=c,accuracy=u[c].mean(),**test(a[c])); row['family']='chance_6' if c in CELLS else 'pooled_descriptive'
    if c not in CELLS: row.update(t=np.nan,df=np.nan,p_raw=np.nan)
    cond.append(row)
for family,keys in [('cell_pairs_15',CELLS),('pooled_pairs_3',POOLS)]:
    for i,j in combinations(keys,2): pairs.append(dict(first=i,second=j,family=family,**test(a[i]-a[j])))
for label,content in [('condition_summary',cond),('pairwise_comparisons',pairs)]:
    x=pd.DataFrame(content); x['p_holm']=np.nan
    for f,group in x.dropna(subset=['p_raw']).groupby('family'):
        assert len(group)==int(f.rsplit('_',1)[-1]); x.loc[group.index,'p_holm']=multipletests(group.p_raw,method='holm')[1]
    path=O/(label+'.csv'); assert not path.exists(); x.to_csv(path,index=False); print(x.round(6).to_string(index=False))
scores.to_csv(O/'participant_cell_scores.csv',index=False); a.to_csv(O/'participant_dprime_wide.csv')
(O/'manifest.json').write_text(json.dumps({'ledger_sha256':sha(SRC),'plan_sha256':sha(O/'analysis_note.md'),'runner_sha256':sha(Path(__file__)),'input_kind':'derived_behavior_ledger','outputs_sha256':{p.name:sha(p) for p in sorted(O.glob('*.csv'))}},indent=2)+'\n')
