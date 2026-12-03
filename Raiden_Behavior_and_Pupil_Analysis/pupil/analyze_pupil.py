"""Fit the Raiden pupil–subsequent recognition models; see analysis_plan.md."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster, cov_cluster_2groups
from statsmodels.stats.multitest import multipletests

HERE=Path(__file__).resolve().parent
KEY=['participant','session','trial']
CELLS=['FT','NT','FD','ND','BF','BN']

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def fit(d,interact):
    g=d.participant.nunique(); assert g>=10 and d.groupby('block').recognition_correct.nunique().eq(2).all()
    block=pd.get_dummies(d.block,dtype=float)
    arr=[block, pd.DataFrame({c:d.cell.eq(c).astype(float) for c in CELLS[:4]}), d[['log_pre_z','order24']],pd.get_dummies(d.correct_key,dtype=float).reindex(columns=[2,3,4],fill_value=0)]
    x=d.response_pct_z
    arr.append(pd.DataFrame({c:x*d.cell.eq(c) for c in CELLS}) if interact else pd.DataFrame({'pooled':x}))
    X=pd.concat(arr,axis=1).to_numpy(); y=d.recognition_correct.to_numpy()
    assert np.linalg.matrix_rank(X)==X.shape[1]
    m=sm.GLM(y,X,family=sm.families.Binomial()).fit(maxiter=100,tol=1e-10)
    assert m.converged and np.isfinite(m.params).all() and np.max(np.abs(m.params))<15 and np.max(np.abs(X.T@(y-m.fittedvalues)))<1e-5
    part=pd.factorize(d.participant)[0]; img=pd.factorize(d.image)[0]
    cp=cov_cluster(m,part); ci=cov_cluster_2groups(m,part,img)[0]
    B=np.eye(X.shape[1]); C={c:B[-6+i] for i,c in enumerate(CELLS)} if interact else {'pooled':B[-1],'prestimulus':B[len(block.columns)+4]}
    if interact: C.update({'FT_minus_NT':C['FT']-C['NT'],'FD_minus_ND':C['FD']-C['ND']})
    scores=[]
    for clustering,V in [('participant',cp),('participant_image',ci)]:
        if interact:
            L=np.stack([C[c]-C['BN'] for c in CELLS[:-1]]); b=L@m.params; V5=L@V@L.T
            assert np.linalg.eigvalsh(V5).min()>0
            f=float(b@np.linalg.solve(V5,b)/5)
            scores.append(dict(clustering=clustering,term='heterogeneity',stat=f,df_num=5,p_raw=stats.f.sf(f,5,g-1)))
        for name,c in C.items():
            b=float(c@m.params); se=np.sqrt(c@V@c); assert np.isfinite(se) and se>0
            q=stats.t.ppf(.975,g-1); t=b/se
            scores.append(dict(clustering=clustering,term=name,beta=b,se=se,odds_ratio=np.exp(b),low=np.exp(b-q*se),high=np.exp(b+q*se),stat=t,df_num=1,p_raw=2*stats.t.sf(abs(t),g-1)))
    return pd.DataFrame(scores).assign(n=len(d),participants=g,sessions=d.block.nunique(),df_den=g-1),dict(rank=X.shape[1],condition_number=np.linalg.cond(X),fitted_min=m.fittedvalues.min(),fitted_max=m.fittedvalues.max(),iterations=m.fit_history['iteration'],score_max=np.max(abs(X.T@(y-m.fittedvalues))))

def inference(d):
    frames=[]; checks=[]
    for mask,sel in [('strict',d.strict.eq(1)),('display_contained',d.display_contained.eq(1)),('fresh_background',d.strict.eq(1) & ~d.previous_any)]:
        z=d.loc[sel].copy(); assert z.participant.nunique()==20; assert z.groupby('cell').participant.nunique().eq(20).all()
        for interaction in [False,True]:
            est,diag=fit(z,interaction); est=est.loc[est.clustering.eq('participant') | (mask=='strict')].copy(); frames.append(est.assign(mask=mask)); checks.append(dict(mask=mask,interaction=interaction,**diag))
    e=pd.concat(frames,ignore_index=True); e['family']=e.term.map(lambda x:'global_2' if x in ['pooled','heterogeneity'] else 'simple_6' if x in CELLS else 'direct_2' if x.endswith(('_NT','_ND')) else 'diagnostic_1')
    e['p_holm']=e.groupby(['mask','clustering','family']).p_raw.transform(lambda x:multipletests(x,method='holm')[1]); assert len(e)==44
    return e,pd.DataFrame(checks)

def join(features,ledger):
    kw={'dtype':{'participant':str},'float_precision':'round_trip'}
    b=pd.read_csv(ledger,**kw); p=pd.read_csv(features,**kw)
    assert len(b)==len(p)==5760 and not b.duplicated(KEY).any() and not p.duplicated(KEY).any() and not b.duplicated(KEY[:2]+['recognition_trial']).any()
    options=[f'option{i}' for i in range(1,5)]
    extra=options if set(options).issubset(b) else []
    x=p.merge(b[KEY+['cell','image','correct_key','recognition_key','recognition_correct','previous_any']+extra],on=KEY,validate='one_to_one',suffixes=('','_b'))
    assert len(x)==5760 and x.cell.eq(x.cell_b).all() and x.recognition_key.isin([1,2,3,4]).all()
    assert x.correct_key.isin([1,2,3,4]).all() and x.recognition_correct.eq(x.recognition_key.eq(x.correct_key)).all()
    if extra:  # Authorized project stage only; option identities are not packaged.
        match=x[extra].to_numpy()==x.image.to_numpy()[:,None]
        assert (match.sum(axis=1)==1).all() and np.array_equal(match.argmax(axis=1)+1,x.correct_key)
    return x.assign(block=x.participant+':'+x.session.astype(str),order24=(x.trial-36.5)/24)

def main(bdir,features_dir,out):
    f=features_dir/'blinded_pupil_features.csv'; b=bdir/'behavior_trials.csv'
    rec=json.loads((features_dir/'blinded_receipt.json').read_text())
    portable=bdir/'ledger_receipt.json'
    expected=json.loads(portable.read_text())['ledger_sha256'] if portable.exists() else json.loads((bdir/'analysis_manifest.json').read_text())['outputs_sha256'][b.name]
    assert sha(f)==rec['features_sha256'] and sha(HERE/'analysis_plan.md')==rec['plan_sha256'] and sha(b)==expected
    d=join(f,b); assert (d.strict.sum(),d.display_contained.sum(),d.recognition_correct.sum())==(4662,4296,2560)
    out.mkdir(parents=True,exist_ok=True)
    summary=[]
    for c in CELLS:
        a=d[d.cell.eq(c)]; z=a[a.strict.eq(1)]; vars=['pre_relative','post_relative','response_pct']
        pc=z.groupby(KEY[:2])[vars].mean().groupby('participant').mean(); s=z.groupby(KEY[:2]).size(); assert len(pc)==20
        summary.append(dict(cell=c,assigned=len(a),strict=len(z),display_contained=int(z.display_contained.sum()),participants=len(pc),sessions=len(s),accuracy_retained=z.recognition_correct.mean(),accuracy_not_retained=a.loc[a.strict.eq(0),'recognition_correct'].mean(),min_trials_per_eligible_session=int(s.min()),**pc.mean().to_dict()))
    e,diag=inference(d); e.to_csv(out/'model_results_python.csv',index=False); diag.to_csv(out/'model_diagnostics.csv',index=False); pd.DataFrame(summary).to_csv(out/'condition_support_python.csv',index=False)
    print(e.loc[(e['mask']=='strict') & (e.clustering=='participant')].round(5).to_string(index=False)); print(diag.round(5).to_string(index=False))

if __name__=='__main__':
    p=[Path(x) for x in sys.argv[1:]]; main(*(p+[HERE.parent/'behavior/data',HERE/'data',HERE.parent/'pupil_rerun'][len(p):]))
