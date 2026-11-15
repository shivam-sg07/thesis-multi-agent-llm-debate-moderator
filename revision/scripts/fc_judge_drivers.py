import json, sys, pandas as pd
sys.path.insert(0,'evaluation'); sys.path.insert(0,'.')
from loader import load_debate_results_file

trs={(t.topic_slug,str(t.run_id)):t for t in load_debate_results_file('runs/batch_mixed_20261002_112010.json')}
prov={}
for blk in json.load(open('runs/batch_mixed_20261002_112010.json')):
    for r in blk['runs']: prov[(r['topic_slug'],f"run_{r['run_id']}")]=r['_models']['agent_model'].split('/')[-1]
C=['no_internal_contradiction','challenged_claims_addressed','no_silent_abandonment','evidence_used_consistently']
def load(f):
    rows={}
    for l in open(f):
        r=json.loads(l)
        if r.get('ok'): rows[r['key']]=r
    d=pd.DataFrame(rows.values())
    for c in C: d[c]=d.checks.apply(lambda x:bool(x[c]))
    d['nturns']=[len(trs[(a,str(b))].agent_turns_in_round(g,n)) for a,b,g,n in zip(d.topic_slug,d.run_id,d.agent,d['round'])]
    d['model']=[prov.get((a,b),'?') for a,b in zip(d.topic_slug,d.run_id)]
    d['debate']=d.topic_slug+'|'+d.run_id.astype(str)
    return d
ds=load('revision/results/fc__deepseek-ai_DeepSeek-V4.1-Flash.jsonl')
ll=load('revision/results/fc__meta-llama_Llama-3.3-70B-Instruct.jsonl')
print("turns/round:", ds.groupby('condition').nturns.mean().round(2).to_dict())
for nm,d in [('DeepSeek',ds),('Llama',ll)]:
    print(f"\n{nm} score cond x model"); print(d.pivot_table(index='condition',columns='model',values='score',aggfunc='mean').round(2))
ds['nb']=ds.nturns.clip(upper=4)
print("\nDeepSeek check1 pass by cond x turns-in-round (capped 4)"); print(ds.pivot_table(index='condition',columns='nb',values='no_internal_contradiction',aggfunc='mean').round(2))
print("\nDeepSeek score by cond x turns"); print(ds.pivot_table(index='condition',columns='nb',values='score',aggfunc='mean').round(2))
print(ds.pivot_table(index='condition',columns='nb',values='score',aggfunc='count'))

from scipy import stats
print("B4 vs B1 within agent model and turn count (DeepSeek)")
for mdl in ds.model.unique():
    for nb in [1,2,3]:
        a=ds[(ds.condition=="B4")&(ds.model==mdl)&(ds.nb==nb)].score; b=ds[(ds.condition=="B1")&(ds.model==mdl)&(ds.nb==nb)].score
        if len(a)>5 and len(b)>5: print(mdl,nb,len(a),len(b),round(a.mean(),2),round(b.mean(),2),round(stats.mannwhitneyu(a,b).pvalue,3))
