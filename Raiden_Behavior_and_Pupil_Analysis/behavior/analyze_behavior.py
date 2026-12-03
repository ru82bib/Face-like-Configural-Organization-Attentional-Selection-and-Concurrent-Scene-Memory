from pathlib import Path
import collections, csv, hashlib, json, re, sys
import numpy as np
import pandas as pd
from scipy import linalg, stats
from statsmodels.stats.multitest import multipletests

O=Path(__file__).resolve().parent; OUT=O/'results_v2'
KEY=['participant','session','trial']; INST={'FT':'F','ND':'F','BF':'F','NT':'N','FD':'N','BN':'N'}
CELLS=list(INST); W={'overall':{'FT':.5,'NT':-.5,'FD':.5,'ND':-.5},'interaction':{'FT':1,'NT':-1,'FD':-1,'ND':1},'target':{'FT':1,'NT':-1},'distractor':{'FD':1,'ND':-1}}
BL={'FT_vs_no_item':{'FT':1,'BF':-1},'FD_vs_no_item':{'FD':1,'BN':-1},'NT_vs_no_item':{'NT':1,'BN':-1},'ND_vs_no_item':{'ND':1,'BF':-1},'face_vs_no_item':{'FT':.5,'FD':.5,'BF':-.5,'BN':-.5},'nonface_vs_no_item':{'NT':.5,'ND':.5,'BF':-.5,'BN':-.5},'no_item_pooled':{'BF':.5,'BN':.5}}
REG={'accuracy':W,'recognition_rt':W,'encoding_rt':{'target':W['target']}}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def save(d,f): pd.DataFrame(d).to_csv(OUT/f,index=False)
def assembly():
    src=O/'data/behavior_trials.csv'; meta=json.loads((O/'data/ledger_receipt.json').read_text())
    assert sha(src)==meta['ledger_sha256'], 'Derived input checksum mismatch'
    d=pd.read_csv(src,dtype={'participant':str,'image':str},float_precision='round_trip')
    assert list(d)==meta['columns'] and len(d)==meta['trials']==5760
    assert sorted(d.participant.unique())==meta['participants'] and len(meta['participants'])==20
    assert not d.duplicated(KEY).any() and not d.duplicated(['participant','session','recognition_trial']).any()
    assert d.groupby(['participant','session','cell']).size().eq(24).all()
    assert d.groupby(['participant','session']).size().eq(72).all()
    assert d.groupby(['participant','cell']).size().eq(48).all()
    assert d.cell.map(INST).eq(d.instruction).all()
    assert d.correct_key.isin([1,2,3,4]).all() and d.recognition_key.isin([1,2,3,4]).all()
    assert d.correct_key.eq(d.recognition_key).eq(d.recognition_correct).all()
    assert d.groupby(['participant','cell','correct_key']).size().eq(12).all()
    assert d.encoding_press.isin([0,1]).all() and d.encoding_press.eq(d.encoding_rt_status.eq('pass')).all()
    assert d.encoding_rt_ms.notna().eq(d.encoding_press.eq(1)).all()
    assert d.recognition_rt_status.eq('pass').all() and d.recognition_rt_ms.gt(0).all()
    return d, {str(src.relative_to(O)):sha(src)}

def summarize(values):
    a=values.dropna().to_numpy(float); n=len(a)
    if n<2: return dict(n=n,estimate=float(np.mean(a)) if n else np.nan,low=np.nan,high=np.nan,p=np.nan)
    mu=a.mean(); se=a.std(ddof=1)/np.sqrt(n); crit=stats.t.ppf(.975,n-1); p=2*stats.t.sf(abs(mu)/se,n-1) if se else (1. if mu==0 else 0.)
    return dict(n=n,estimate=mu,low=mu-crit*se,high=mu+crit*se,p=p)

def transform(d,ep,variant):
    if variant=='fresh': d=d[~d.previous_any]
    elif variant=='no_restart_sessions': d=d[~d.restart_session]
    if ep=='accuracy': y=100*d.recognition_correct if variant!='omissions_as_wrong' else 100*d.recognition_correct.fillna(0); fun='mean'
    elif ep=='encoding_hit': y=(100*d.encoding_press).where(d.role.eq('target')); fun='mean'
    elif ep=='encoding_rt':
        y=d.encoding_rt_ms.where(d.role.eq('target') & d.encoding_rt_status.eq('pass')); fun='median'
        if variant=='deadline_500': y=y.where(y<=500)
    else:
        y=d.recognition_rt_ms.where(d.recognition_rt_status.eq('pass') & (True if variant=='all_choices' else d.recognition_correct.eq(1))); fun='median'
    return d.assign(y=y).groupby(['participant','session','cell'],as_index=False).y.agg(value=fun,trials='count')

def subject(c,w,n_session,match=False):
    cells=list(w); keep=c[c.cell.isin(cells)&c.trials.ge(5)].copy(); coef=pd.Series(w)
    if match:
        need=collections.Counter(INST[x] for x in cells); keep['i']=keep.cell.map(INST)
        enough=keep.groupby(['participant','session','i']).cell.transform('size').eq(keep.i.map(need)); keep=keep[enough]
    a=keep.groupby(['participant','cell']).agg(value=('value','mean'),sessions=('session','size')).reset_index(); good=a.loc[a.sessions>=n_session]; wide=good.pivot(index='participant',columns='cell',values='value').reindex(columns=cells).dropna()
    used=keep[keep.participant.isin(wide.index)]
    return wide.dot(coef.loc[cells]),int(used.trials.sum())

def fit_design(d):
    # Absorb participant and exact-image dummies by QR; test design rank without y.
    a=d[d.recognition_correct.notna()].copy(); fix=pd.get_dummies(a[['participant','image']],drop_first=True,dtype=float).to_numpy(); fix=np.column_stack([np.ones(len(a)),fix]); Q,R,piv=linalg.qr(fix,mode='economic',pivoting=True)
    # Disconnected participant–image groups give redundant nuisance intercepts.
    # Project onto the full nuisance span without shrinking the scientific model.
    diag=np.abs(np.diag(R)); rank0=int((diag>diag[0]*max(fix.shape)*np.finfo(float).eps).sum()); Q=Q[:,:rank0]
    Z=pd.concat([pd.get_dummies(pd.Categorical(a.cell,categories=CELLS),prefix='cell',drop_first=True,dtype=float),pd.get_dummies(a.session.astype(str).to_numpy(),prefix='session',drop_first=True,dtype=float),pd.get_dummies(a.correct_key.astype(str).to_numpy(),prefix='position',drop_first=True,dtype=float)],axis=1); x=Z.to_numpy(); rx=x-Q@(Q.T@x); rank=int(np.linalg.matrix_rank(rx)); return a,Q,rx,list(Z),rank,rank0,fix.shape[1]

def fit_item(design):
    d,Q,X,names,rank,rank0,fixcols=design
    receipt=dict(fixed_rank=rank0,fixed_input_columns=fixcols,residualized_rank=rank,required_rank=len(names))
    if rank!=len(names): return [],dict(**receipt,status='rank_failed')
    y=d.recognition_correct.to_numpy()*100; yy=y-Q@(Q.T@y); beta=linalg.lstsq(X,yy)[0]; u=yy-X@beta; bread=linalg.inv(X.T@X); N=len(d); K=rank0+rank
    scores=pd.DataFrame(X*u[:,None]); cov=np.zeros((rank,rank)); clusters=[]
    for key,sgn in [(['participant'],1),(['image'],1),(['participant','image'],-1)]:
        g=scores.groupby([d[k].reset_index(drop=True) for k in key]).sum().to_numpy(); G=len(g); clusters.append(G); cov+=sgn*(G/(G-1))*((N-1)/(N-K))*(g.T@g)
    cov=bread@cov@bread; df=clusters[0]-1; results=[]
    for name,w in W.items():
        v=np.array([w.get(z.removeprefix('cell_'),0.) if z.startswith('cell_') else 0. for z in names]); mu=v@beta; var=v@cov@v; se=np.sqrt(var) if np.isfinite(var) and var>0 else np.nan; crit=stats.t.ppf(.975,df)
        results.append(dict(contrast=name,n_participant=clusters[0],n_image=clusters[1],trials=N,df=df,estimate=mu,low=mu-se*crit,high=mu+se*crit,p=2*stats.t.sf(abs(mu)/se,df),se=se))
    return results,dict(**receipt,status='ok',clusters=clusters)

def main():
    assert not OUT.exists(); OUT.mkdir(mode=0o700)
    d,hashes=assembly(); reg=[]
    for ep,ww in REG.items():
        for k,w in ww.items(): reg.append(dict(endpoint=ep,contrast=k,family=('encoding_rt_1' if ep=='encoding_rt' else ep+('_primary_2' if k in ('overall','interaction') else '_secondary_2')),weights=json.dumps(w)))
    save(reg,'contrast_registry.csv'); spec={(r['endpoint'],r['contrast']):r['family'] for r in reg}
    image=d.groupby(['image','cell']).size().unstack(fill_value=0).reindex(columns=CELLS); save(image.reset_index(),'item_support.csv')
    design=fit_design(d); save(d,'behavior_trials.csv')
    ledger=[]; desc=[]; vc=[]; part=[]; loco=[]; support=[]
    variants={'accuracy':['primary','fresh','no_restart_sessions'],'encoding_rt':['primary','deadline_500','fresh','no_restart_sessions'],'recognition_rt':['primary','all_choices','fresh','no_restart_sessions'],'encoding_hit':['primary']}
    if d.recognition_correct.isna().any(): variants['accuracy'].append('omissions_as_wrong')
    for ep,vv in variants.items():
        main_scores={}
        for variant in vv:
            cc=transform(d,ep,variant); ns=2 if variant=='primary' else 1
            for r in cc.itertuples(index=False): support.append(dict(endpoint=ep,variant=variant,**r._asdict()))
            weights=REG.get(ep,{'target':W['target']})
            for name,w in weights.items():
                score,ntrial=subject(cc,w,ns); info=summarize(score); family=spec.get((ep,name),'descriptive')
                if variant=='primary': main_scores[name]=score
                row=dict(endpoint=ep,variant=variant,contrast=name,family=family,trials=ntrial,primary_matched_estimate=float(main_scores[name].reindex(score.index).dropna().mean()),**info)
                if ep=='encoding_hit': row['p']=np.nan
                ledger.append(row)
                for pid,value in score.items(): part.append(dict(endpoint=ep,variant=variant,contrast=name,participant=pid,value=value))
                if variant=='primary' and ep!='encoding_hit':
                    for pid in score.index: loco.append(dict(endpoint=ep,contrast=name,left_out=pid,estimate=score.drop(pid).mean()))
            if variant!='primary': continue
            for k in CELLS:
                a,n=subject(cc,{k:1},2); z=summarize(a); z.pop('p'); desc.append(dict(endpoint=ep,cell=k,trials=n,**z))
            if ep in ('accuracy','recognition_rt'):
                for k,w in BL.items():
                    a,n=subject(cc,w,2,match=True); z=summarize(a); z.pop('p'); vc.append(dict(endpoint=ep,contrast=k,trials=n,**z));
                    for pid,value in a.items(): part.append(dict(endpoint=ep,variant='descriptive_no_item',contrast=k,participant=pid,value=value))
    result=pd.DataFrame(ledger); result['p_holm']=np.nan
    for (_,fam),g in result[result.family.ne('descriptive')].groupby(['variant','family']):
        p=g.p.fillna(1); result.loc[g.index,'p_holm']=np.where(g.p.notna(),multipletests(p,method='holm')[1],np.nan)
    no=d.groupby(['participant','session','cell']).encoding_press.agg(['mean','size']).reset_index(); comp=no.groupby(['participant','cell'])['mean'].mean().multiply(100).unstack(); nb=[]
    for c in CELLS:
        z=summarize(comp[c]); z.pop('p'); nb.append(dict(cell=c,metric='hit_rate' if c.endswith('T') else 'false_alarm_rate',**z))
    positions=d.groupby(['cell','correct_key','recognition_key'],dropna=False).size().rename('n').reset_index()
    it,dr=fit_item(design)
    for x,n in [(result,'contrasts.csv'),(desc,'cell_descriptives.csv'),(vc,'no_item_descriptives.csv'),(part,'participant_contrasts.csv'),(loco,'leave_one_out.csv'),(support,'session_support.csv'),(nb,'encoding_response_rates.csv'),(positions,'response_positions.csv'),(it,'item_order_sensitivity.csv')]: save(x,n)
    (OUT/'item_model_receipt.json').write_text(json.dumps(dr,indent=2)+'\n')
    checks=dict(rows=len(d),rt_by_phase={k:d[k+'_rt_status'].value_counts().to_dict() for k in ('encoding','recognition')},rt_500_removed=int((d.role.eq('target') & d.encoding_rt_status.eq('pass') & d.encoding_rt_ms.gt(500)).sum()),repeated_backgrounds=d.groupby('participant')[['previous_encoding','previous_recognition','previous_as_foil','previous_any','restart_session']].sum().loc[sorted(d.loc[d.restart_session,'participant'].unique())].to_dict('index'),image_count=len(image),images_face_nonface_in_target=int((image.FT.gt(0)&image.NT.gt(0)).sum()),images_face_nonface_in_distractor=int((image.FD.gt(0)&image.ND.gt(0)).sum()))
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n'); (OUT/'analysis_manifest.json').write_text(json.dumps({'software':{'python':sys.version,'pandas':pd.__version__,'numpy':np.__version__},'derived_inputs_sha256':hashes,'plan_and_code_sha256':{p.name:sha(p) for p in (O/'analysis_plan.md',O/'analysis_plan_v2_RT_addendum.md',Path(__file__))},'outputs_sha256':{p.name:sha(p) for p in sorted(OUT.iterdir())}},indent=2)+'\n')
    print(result.round(4).to_string(index=False)); print(checks,dr)

if __name__=='__main__': main()
