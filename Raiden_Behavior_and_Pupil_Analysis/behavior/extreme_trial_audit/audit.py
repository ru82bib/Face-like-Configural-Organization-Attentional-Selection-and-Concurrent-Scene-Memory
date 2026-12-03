from collections import Counter, defaultdict
from pathlib import Path
import csv, hashlib, json, math

out = Path(__file__).resolve().parent
ana = out.parent
ledger = ana/'results_v2/behavior_trials.csv'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def write(name, rows):
    p=out/name
    with p.open('x', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    assert read(p)==[{k:str(v) for k,v in r.items()} for r in rows]

v2=json.loads((ledger.parent/'analysis_manifest.json').read_text())
v3=json.loads((ana/'results_v3/receipt.json').read_text())
assert sha(ledger)==v2['outputs_sha256'][ledger.name]==v3['ledger_sha256']
D=read(ledger); bycell=defaultdict(list); bypc=defaultdict(list); byp=defaultdict(list)
E=[]; R=[]; outputs=[]
assert len(D)==5760 and len({(d['participant'],d['session'],d['trial']) for d in D})==5760
assert len({d['participant'] for d in D})==20
for d in D:
    p,s,et,rt=d['participant'],d['session'],int(d['trial']),int(d['recognition_trial'])
    hit=bool(int(d['encoding_press'])); rcorrect=d['correct_key']==d['recognition_key']
    assert rcorrect==bool(int(d['recognition_correct'])) and d['recognition_key'] in ('1','2','3','4')
    row=dict(participant_id=p,session=int(s),condition=d['cell'],encoding_trial=et,recognition_trial=rt,encoding_outcome=('hit' if hit else 'miss') if d['role']=='target' else ('false_alarm' if hit else 'correct_no_go'),encoding_rt_ms=d['encoding_rt_ms'],recognition_outcome='correct' if rcorrect else 'incorrect',recognition_rt_ms=d['recognition_rt_ms'])
    bycell[p,int(s),d['cell']].append(row); bypc[p,d['cell']].append(row); byp[p].append(row)
    if hit: E.append(row)
    R.append(row)

sparse=[]; index=[]
for (p,s,c),rows in sorted(bycell.items()):
    assert len(rows)==24
    for phase,field,val in [('encoding','encoding_outcome','hit'),('recognition','recognition_outcome','correct')]:
        if phase=='encoding' and c not in ('FT','NT'): continue
        eligible=[r for r in rows if r[field]==val]
        if len(eligible)>=5: continue
        key=phase+'_trial'; listed=lambda rs:' '.join(str(r[key]) for r in sorted(rs,key=lambda r:r[key]))
        sparse.append(dict(phase=phase,participant_id=p,session=s,condition=c,eligible=len(eligible),total=len(rows),eligible_trial_numbers=listed(eligible),other_trial_numbers=listed([r for r in rows if r[field]!=val])))
        index.extend({'review_flag':'sparse_'+phase,**r} for r in rows)
ref=read(ana/'results_v3/rt_session_support.csv'); assert sha(ana/'results_v3/rt_session_support.csv')==v3['outputs']['rt_session_support.csv']
assert {(a['phase'],a['participant_id'],a['session'],a['condition'],a['eligible']) for a in sparse}=={(r['endpoint'].split('_')[0],r['participant'],int(r['session']),r['cell'],int(r['hits'])) for r in ref if int(r['hits'])<5}

def rt_value(x,phase): return float(x[phase+'_rt_ms'])
Eh=[r for r in E if r['encoding_outcome']=='hit']; Rc=[r for r in R if r['recognition_outcome']=='correct']
counts={}
for phase,pool in [('encoding_recorded',E),('encoding_hits',Eh),('recognition_all_choices',R),('recognition_correct',Rc)]:
    domain=phase.split('_')[0]; ordered=sorted(pool,key=lambda r:(rt_value(r,domain),r['participant_id'],r['session'],r[domain+'_trial']))
    small=[r for r in ordered if rt_value(r,domain)<100]
    long=[r for r in ordered if rt_value(r,domain)>(500 if domain=='encoding' else 10000)]
    counts[phase]=dict(n=len(pool),min_ms=rt_value(ordered[0],domain),max_ms=rt_value(ordered[-1],domain),under_100ms=len(small),above_review_value=len(long),review_value_ms=500 if domain=='encoding' else 10000)
    if phase in ('encoding_hits','recognition_correct','recognition_all_choices'):
        for side,subset in [('fastest_5',ordered[:5]),('slowest_5',ordered[-5:][::-1]),('under_100ms',small),('long_review',long)]:
            outputs.extend({'subset':phase,'review_flag':side,'rank_within_list':i,**r} for i,r in enumerate(subset,1))
assert len(E)==1416 and len(Eh)==1287 and len(R)==5760 and len(Rc)==2560 and counts['encoding_hits']['above_review_value']==8

correct=lambda rows:sum(r['recognition_outcome']=='correct' for r in rows)
score_cell={k:correct(rows) for k,rows in bypc.items()}; score_p={k:correct(rows) for k,rows in byp.items()}
extremes=[]
for level,score,groups in [('participant_overall_accuracy',score_p,byp),('participant_condition_accuracy',score_cell,bypc)]:
    for lim,fn in [('lowest',min),('highest',max)]:
        boundary=fn(score.values())
        for k,n in sorted(score.items()):
            if n!=boundary: continue
            rows=groups[k]; tag=level+'_'+lim
            extremes.append(dict(flag=tag,participant_id=rows[0]['participant_id'],condition=k[1] if isinstance(k,tuple) else 'all',correct=n,trials=len(rows)))
            index.extend({'review_flag':tag,**r} for r in rows)
write('Raiden_Sparse_Session_Trial_Numbers.csv',sparse)
write('Raiden_RT_Review_Trials.csv',outputs)
write('Raiden_Accuracy_And_Sparse_Trial_Index.csv',index)
receipt=dict(counts=counts,sparse=sparse,accuracy_extremes=extremes,index_rows=len(index),rt_review_rows=len(outputs),ledger_sha256=sha(ledger),input_kind='derived_behavior_ledger',output_sha256={p.name:sha(p) for p in out.glob('*.csv')})
(out/'audit_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2)); print('Selected RT examples:'); [print(r) for r in outputs if r['review_flag'] in ('fastest_5','slowest_5') and r['rank_within_list']<=2]
