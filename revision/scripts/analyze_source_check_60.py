"""60-source check (15 per condition): reads results/source_check/sheet_60_coded.csv (20 rows checked by the author, 40 coded with web look-ups) and writes source_check_results_60.json."""
import pandas as pd, json
from scipy import stats
s=pd.read_csv("revision/results/source_check/sheet_60_coded.csv").drop(columns=["topic"],errors="ignore")
k=pd.read_csv("revision/results/source_check/key.csv")
prov={}
for blk in json.load(open("runs/batch_mixed_20261002_112010.json")):
    for r in blk["runs"]: prov[(r["topic_slug"],int(r["run_id"]))]=r["_models"]["agent_model"].split("/")[-1]
sh=pd.read_csv("revision/results/source_check/sheet.csv")[["item","specific_title_or_id"]]
d=s.drop(columns=["specific_title_or_id"],errors="ignore").merge(k[["item","condition","topic","run_id"]],on="item").merge(sh,on="item")
d["model"]=[prov[(t,int(r))] for t,r in zip(d.topic,d.run_id)]
E=d["source_exists (yes/no/unclear)"]; S_=d["source_says_it (yes/partly/no/cannot_verify)"]
d["exists"]=E.eq("yes"); d["nonexist"]=E.eq("no"); d["verified"]=E.eq("yes")&S_.eq("yes"); d["supports"]=S_.isin(["yes","partly"]); d["unclear"]=E.eq("unclear")
spec="specific_title_or_id"; d[spec]=d[spec].astype(bool)
def summ(g): return {"n":len(g),"exists%":round(100*g.exists.mean()),"no%":round(100*g.nonexist.mean()),"unclear%":round(100*g.unclear.mean()),"verified%":round(100*g.verified.mean()),"supports_yes_or_partly%":round(100*g.supports.mean()),"specific":int(g[spec].sum()),"specific_nonexist":int((g[spec]&g.nonexist).sum())}
out={"overall":summ(d),"by_condition":{c:summ(g) for c,g in d.groupby("condition")},"by_model":{m:summ(g) for m,g in d.groupby("model")}}
out["fisher_nonexist_model_p"]=round(stats.fisher_exact(pd.crosstab(d.model,d.nonexist)).pvalue,4)
out["fisher_nonexist_B4_vs_rest_p"]=round(stats.fisher_exact(pd.crosstab(d.condition.eq("B4"),d.nonexist)).pvalue,3)
out["fisher_verified_B4_vs_rest_p"]=round(stats.fisher_exact(pd.crosstab(d.condition.eq("B4"),d.verified)).pvalue,3)
sp=d[d[spec]]; out["specific_citations"]={"n":len(sp),"nonexistent":int(sp.nonexist.sum()),"by_condition":{c:f"{int(g.nonexist.sum())}/{len(g)}" for c,g in sp.groupby("condition")},"by_model":{m:f"{int(g.nonexist.sum())}/{len(g)}" for m,g in sp.groupby("model")}}
out["nonspecific_nonexistent"]=int(d[~d[spec]].nonexist.sum())
out["gptoss_by_condition_nonexist"]={c:f"{int(g.nonexist.sum())}/{len(g)}" for c,g in d[d.model=="gpt-oss-120b"].groupby("condition")}
out["model_by_condition"]={c:g.model.value_counts().to_dict() for c,g in d.groupby("condition")}
json.dump(out,open("revision/results/source_check/source_check_results_60.json","w"),indent=1)
print(json.dumps(out,indent=1))
