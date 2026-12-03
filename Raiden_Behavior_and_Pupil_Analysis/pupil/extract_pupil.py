"""Outcome-blind Raiden pupil feature extraction. Usage: python extract_pupil.py [project/root] [output/dir]."""
from pathlib import Path
import hashlib, json, sys
import h5py
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
KEY=['participant','session','trial']
EYE='data_collection/events/eyetracker/'
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def sample_window(samples,start,stop):
    i,j=np.searchsorted(samples['time'],[start,stop]); w=samples[i:j]
    q=w[(w['status']==0)&np.isfinite(w['pupil_measure1'])&(w['pupil_measure1']>0)]
    if len(q)==0: return len(w),0,np.nan,np.inf,np.inf,0
    t=q['time']; gaps=np.diff(np.sort(q['device_time']))
    return len(w),len(q),np.mean(q['pupil_measure1'],dtype='float64'),1000*max(t[0]-start,stop-t[-1],np.diff(t).max(initial=0)),1000*gaps.max(initial=0),int((gaps<1e-7).sum())

def main(root,out):
    qd=root/'results/raiden_qc_20261201'; raw=root/'Raiden/data/data'; out.mkdir(parents=True,exist_ok=True)
    files=['canonical_runs.csv','eye_trial_qc.csv','eye_recording_qc.csv','eye_session_qc.csv','condition_keys.csv','native_window_spotchecks.csv','native_edf_pairing_qc.csv']
    manifest=json.loads((qd/'qc_manifest.json').read_text())['artifacts_sha256']
    assert all(sha(qd/f)==manifest[f] for f in files)
    read=lambda f:pd.read_csv(qd/f,dtype={'participant':str},float_precision='round_trip')
    runs=read(files[0]); rec=read(files[2]).set_index('participant'); sess=read(files[3]); conditions=read(files[4]); spot=read(files[5]); pair=read(files[6]); pair=pair[pair.complete_attempt & pair.timing_fingerprint_support]; assert len(pair)==20 and set(zip(pair.participant,pair.hdf_candidate))==set(zip(runs.participant,runs.hdf.map(lambda p:Path(p).name)))
    qc=read(files[1]).merge(sess[['participant','session','clock_pass','clock_slope','clock_intercept']],on=KEY[:2],validate='many_to_one').merge(conditions,on=KEY,validate='one_to_one')
    assert len(qc)==5760 and not qc.duplicated(KEY).any() and len(runs)==20
    qc['cell']=[{('target','face'):'FT',('target','nonface'):'NT',('distractor','face'):'FD',('distractor','nonface'):'ND'}.get((r,c),'BF' if s=='face' else 'BN') for r,c,s in zip(qc.role,qc.central,qc.instruction)]
    assert qc.groupby('cell').size().eq(960).all()
    hashes={}; results=[]; spot_pass=0
    for run in runs.itertuples(index=False):
        path=raw/run.hdf; digest=sha(path); assert digest==rec.loc[run.participant,'hdf_sha256']; hashes[run.hdf]=digest
        k=qc.loc[qc.participant==run.participant].copy(); assert len(k)==288
        with h5py.File(path,'r') as f:
            ds=f[EYE+'MonocularEyeSampleEvent']; a=ds.fields(['time','device_time','status','pupil_measure1','pupil_measure1_type','eye'])[:]
            bs=f[EYE+'BlinkStartEvent'].fields(['time'])[:]['time']; be=f[EYE+'BlinkEndEvent'].fields(['time','duration'])[:]
        rr=rec.loc[run.participant]; assert set(a['eye'])=={int(rr.hdf_eye)} and set(a['pupil_measure1_type'])=={int(rr.hdf_pupil_types)} and abs(rr.native_sample_hz-1000)<1
        a=a[np.argsort(a['time'],kind='stable')]; assert np.isfinite(a['time']).all()
        stop=be['time']; begin=stop-be['duration']; blink=np.c_[begin,stop]; blink=blink[np.isfinite(blink).all(axis=1)&(blink[:,1]>=blink[:,0])]
        unmatched=[t for t in bs if not len(blink) or np.min(abs(blink[:,0]-t))>.010]
        if unmatched: blink=np.r_[blink,np.c_[unmatched,unmatched]]
        for r in k.itertuples(index=False):
            on=r.clock_intercept+r.clock_slope*r.software_onset; f={}; pass_signal=True
            for name,(u,v) in [('pre',(-.2,0)),('post',(.2,.4))]:
                start,end=on+u,on+v; n,nv,mu,gh,gn,d=sample_window(a,start,end)
                bl=bool(((blink[:,0]-.05<end)&(blink[:,1]+.05>start)).any()); frac=nv/(rr.native_sample_hz*(end-start))
                assert n==getattr(r,name+'_raw') and nv==getattr(r,name+'_pupil') and d==getattr(r,name+'_duplicate_device') and bl==getattr(r,name+'_blink'),(r.participant,r.session,r.trial,name)
                assert np.allclose([frac,gh,gn],[getattr(r,name+x) for x in ('_frac','_gap_ms','_native_gap_ms')],atol=1e-7,rtol=0)
                pass_signal &= frac>=.80 and gh<=20 and gn<=20.00001 and not d and not bl
                f[name+'_mean']=mu
                if r.trial in (1,36,72):
                    # Separate full boolean selection, not the binary-search slice.
                    q=a[(a['time']>=start)&(a['time']<end)]; valid=(q['status']==0)&(q['pupil_measure1']>0)&np.isfinite(q['pupil_measure1']); z=spot[(spot.participant==r.participant)&(spot.session==r.session)&(spot.trial==r.trial)&(spot.window==('base' if name=='pre' else 'post'))]
                    assert len(z)==1 and len(q)==n==int(z.raw.iloc[0]) and valid.sum()==nv==int(z.pupil.iloc[0]); assert np.allclose(np.mean(q['pupil_measure1'][valid],dtype='float64') if nv else np.nan,mu,equal_nan=True); spot_pass+=1
            assert pass_signal==r.signal_pass and (pass_signal and r.clock_pass)==r.strict
            duration=(r.display_stop_logged-r.software_onset)*1000
            results.append(dict(participant=r.participant,session=r.session,trial=r.trial,cell=r.cell,strict=int(r.strict),display_contained=int(r.strict and np.isfinite(duration) and duration>=400),reason=r.reason,display_ms=duration,**f))
    d=pd.DataFrame(results).sort_values(KEY,kind='stable'); g=d.loc[d.strict.eq(1)].copy(); units={'measurement':'native right-eye pupil area','scale_population':'strict onset-locked only'}
    assert len(g)==4662 and g.display_contained.sum()==4296 and g.participant.nunique()==20 and spot_pass==480
    g['response_pct']=100*(g.post_mean/g.pre_mean-1); g['log_pre']=np.log(g.pre_mean)
    for name in ['response_pct','log_pre']:
        cen=g[name]-g.groupby(KEY[:2]+['cell'])[name].transform('mean'); df=len(g)-g.groupby(KEY[:2]+['cell']).ngroups
        units[name+'_sd']=float(np.sqrt(np.sum(cen**2)/df)); assert units[name+'_sd']>0
        g[name+'_z']=cen/units[name+'_sd']; assert g.groupby(KEY[:2]+['cell'])[name+'_z'].mean().abs().max()<1e-12
    ref=g.groupby(KEY[:2]).pre_mean.transform('mean'); g['pre_relative']=100*g.pre_mean/ref; g['post_relative']=100*g.post_mean/ref
    response=['response_pct','response_pct_z','log_pre_z','pre_relative','post_relative']; d=d.merge(g[KEY+response],on=KEY,how='left',validate='one_to_one')
    d.loc[d.strict.eq(0),['pre_mean','post_mean']]=np.nan
    f=out/'blinded_pupil_features.csv'; d.to_csv(f,index=False,float_format='%.17g')
    (out/'blinded_receipt.json').write_text(json.dumps({'features_sha256':sha(f),'plan_sha256':sha(HERE/'analysis_plan.md'),'qc_hashes':{f:manifest[f] for f in files},'hdf_hashes':hashes,'spotchecks':spot_pass,'rows':len(d),'strict':len(g),'display_contained':int(g.display_contained.sum()),'scales':units},indent=2)+'\n')
    print('Outcome-blind freeze:',len(d),'keys;',len(g),'strict;',int(g.display_contained.sum()),'display-contained;',spot_pass,'raw-window spot checks')

if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[1],Path(sys.argv[2]) if len(sys.argv)>2 else HERE)
