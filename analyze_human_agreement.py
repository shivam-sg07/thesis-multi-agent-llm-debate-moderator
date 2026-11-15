"""RQ3: validate the LLM judge against human annotations.
Reads human-annotations/*_rows.csv, computes human-vs-LLM agreement per dimension,
the inter-annotator human ceiling, categorical agreement (fallacy / unsupported),
moderator-correctness, and the MCQ. Writes human-annotations/rq3_findings.json."""
import csv, json, statistics as st
from collections import defaultdict, Counter
from itertools import combinations
import os
# raw exports (with annotator profiles) stay local; the repository ships anonymised copies
D=os.environ.get("HUMAN_ANNOT_DIR") or ("human-annotations/" if os.path.isdir("human-annotations") else "human-annotations-anon/")

def num(x):
    if x is None: return None
    x=str(x).strip()
    if x in ("","NA","N/A","None","none"): return None
    try: return float(x)
    except ValueError: return None

def _load_aliases():
    # Optional local file mapping a name prefix (lower-case, no spaces) to one canonical
    # spelling, for annotators who typed their name differently across sessions.
    # Kept out of the repository; the anonymised data already has consistent IDs.
    try: return json.load(open(D+"aliases.json"))
    except (OSError, ValueError): return {}
ALIASES=_load_aliases()

def norm_name(n):
    n=(n or "").strip(); k=n.replace(" ","").lower()
    for pre, canon in ALIASES.items():
        if k.startswith(pre): return canon
    return n

def rows(f): return list(csv.DictReader(open(D+f)))

def spearman(xs, ys):
    # rank-based Pearson (no scipy dependency)
    def ranks(v):
        order=sorted(range(len(v)), key=lambda i:v[i]); r=[0]*len(v)
        i=0
        while i<len(v):
            j=i
            while j+1<len(v) and v[order[j+1]]==v[order[i]]: j+=1
            avg=(i+j)/2+1
            for k in range(i,j+1): r[order[k]]=avg
            i=j+1
        return r
    rx,ry=ranks(xs),ranks(ys); n=len(xs)
    mx,my=sum(rx)/n,sum(ry)/n
    cov=sum((a-mx)*(b-my) for a,b in zip(rx,ry))
    sx=(sum((a-mx)**2 for a in rx))**.5; sy=(sum((b-my)**2 for b in ry))**.5
    return round(cov/(sx*sy),3) if sx and sy else None

def numeric_agreement(pairs):
    hs=[h for h,l in pairs]; ls=[l for h,l in pairs]; n=len(pairs)
    diffs=[l-h for h,l in pairs]
    return {"n":n,
            "human_mean":round(st.mean(hs),2),"llm_mean":round(st.mean(ls),2),
            "bias_llm_minus_human":round(st.mean(diffs),2),
            "MAE":round(st.mean([abs(d) for d in diffs]),2),
            "within_1_pct":round(100*sum(1 for d in diffs if abs(d)<=1)/n,1),
            "exact_pct":round(100*sum(1 for d in diffs if d==0)/n,1),
            "spearman":spearman(hs,ls)}

def kappa(pairs):  # Cohen's kappa for binary
    n=len(pairs); po=sum(1 for a,b in pairs if a==b)/n
    a1=sum(a for a,b in pairs)/n; b1=sum(b for a,b in pairs)/n
    pe=a1*b1+(1-a1)*(1-b1)
    return round((po-pe)/(1-pe),3) if pe!=1 else None

F={}
# ---------- turn-level numeric dims ----------
tr=rows("turn_annotations_rows.csv")
for r in tr: r["annotator_name"]=norm_name(r["annotator_name"])
turn_dims={"argument_quality":"h_argument_quality","factual_grounding":"h_factual_grounding","responsiveness":"h_responsiveness"}
F["turn_numeric"]={}
for dim,hc in turn_dims.items():
    pairs=[(num(r[hc]),num(r["llm_"+dim])) for r in tr]
    pairs=[(h,l) for h,l in pairs if h is not None and l is not None]
    F["turn_numeric"][dim]=numeric_agreement(pairs)

# ---------- categorical: unsupported claim + fallacy ----------
uns=[(1 if r["h_unsupported_claim"]=="yes" else 0, 1 if r["llm_unsupported_claim"]=="yes" else 0)
     for r in tr if r["h_unsupported_claim"] in ("yes","no") and r["llm_unsupported_claim"] in ("yes","no")]
F["unsupported_claim"]={"n":len(uns),
    "agreement_pct":round(100*sum(1 for a,b in uns if a==b)/len(uns),1),
    "kappa":kappa(uns),
    "human_flag_rate":round(100*sum(a for a,b in uns)/len(uns),1),
    "llm_flag_rate":round(100*sum(b for a,b in uns)/len(uns),1)}
# fallacy: binary present vs none (treat not_sure as excluded)
fal=[(0 if r["h_fallacy"]=="none" else 1, 0 if r["llm_fallacy"]=="none" else 1)
     for r in tr if r["h_fallacy"]!="not_sure"]
F["fallacy_binary"]={"n":len(fal),
    "agreement_pct":round(100*sum(1 for a,b in fal if a==b)/len(fal),1),
    "kappa":kappa(fal),
    "human_flag_rate":round(100*sum(a for a,b in fal)/len(fal),1),
    "llm_flag_rate":round(100*sum(b for a,b in fal)/len(fal),1)}

# ---------- moderator correctness ----------
mc=[r["h_mod_correct"] for r in tr if r["h_mod_correct"] in ("yes","no")]
F["moderator_correct"]={"n":len(mc),"pct_correct":round(100*mc.count("yes")/len(mc),1)}

# ---------- round-level dims ----------
rr=rows("round_annotations_rows.csv")
for r in rr: r["annotator_name"]=norm_name(r["annotator_name"])
F["round_numeric"]={}
for dim in ["stance_integrity","overall_coherence","position_drift"]:
    pairs=[(num(r["h_"+dim]),num(r["llm_"+dim])) for r in rr]
    pairs=[(h,l) for h,l in pairs if h is not None and l is not None]
    if pairs: F["round_numeric"][dim]=numeric_agreement(pairs)

# ---------- inter-annotator ceiling (turns scored by >=2 humans) ----------
def ceiling(data, dims_hcols, key):
    out={}
    for dim,hc in dims_hcols.items():
        byitem=defaultdict(list)
        for r in data:
            v=num(r[hc])
            if v is not None: byitem[key(r)].append(v)
        diffs=[]
        for item,vals in byitem.items():
            if len(vals)>=2:
                diffs+=[abs(a-b) for a,b in combinations(vals,2)]
        if diffs:
            out[dim]={"n_pairs":len(diffs),"MAE":round(st.mean(diffs),2),
                      "within_1_pct":round(100*sum(1 for d in diffs if d<=1)/len(diffs),1)}
    return out
F["human_ceiling_turn"]=ceiling(tr,turn_dims,lambda r:(r["debate_id"],r["turn_number"]))
F["human_ceiling_round"]=ceiling(rr,{d:"h_"+d for d in ["stance_integrity","overall_coherence","position_drift"]},
                                 lambda r:(r["debate_id"],r["round"],r["agent_name"]))

# ---------- Krippendorff's alpha (interval, coincidence-matrix) ----------
def kripp_interval(units):
    """units: list of lists of numeric ratings per item. Interval metric (c-k)^2."""
    o=defaultdict(float)
    for vals in units:
        m=len(vals)
        if m<2: continue
        for i in range(m):
            for j in range(m):
                if i!=j: o[(vals[i],vals[j])]+=1.0/(m-1)
    vs=sorted({c for c,k in o})
    n_c={c:sum(o.get((c,k),0) for k in vs) for c in vs}; n=sum(n_c.values())
    if n<2: return None
    Do=sum(o[(c,k)]*(c-k)**2 for c,k in o)
    De=sum(n_c[c]*n_c[k]*(c-k)**2 for c in vs for k in vs)/(n-1)
    return round(1-Do/De,3) if De else None

def alpha_for(data, hcol, lcol, key):
    byitem=defaultdict(dict); llm={}
    for r in data:
        v=num(r[hcol])
        if v is not None: byitem[key(r)][norm_name(r["annotator_name"])]=v
        lv=num(r[lcol])
        if lv is not None: llm[key(r)]=lv
    human=[list(d.values()) for d in byitem.values()]
    hllm=[list(d.values())+([llm[k]] if k in llm else []) for k,d in byitem.items()]
    return {"human_only":kripp_interval(human),"human_plus_llm":kripp_interval(hllm)}

F["krippendorff"]={}
for dim in ["argument_quality","factual_grounding","responsiveness"]:
    F["krippendorff"][dim]=alpha_for(tr,"h_"+dim,"llm_"+dim,lambda r:(r["debate_id"],r["turn_number"]))
for dim in ["stance_integrity","overall_coherence","position_drift"]:
    F["krippendorff"][dim]=alpha_for(rr,"h_"+dim,"llm_"+dim,lambda r:(r["debate_id"],r["round"],r["agent_name"]))

# ---------- MCQ ----------
fr=rows("final_annotations_rows.csv")
F["mcq"]={"n":len(fr),"choices":dict(Counter(x["mcq_label"] for x in fr))}
F["annotators"]=len(set(norm_name(r["annotator_name"]) for r in tr))

json.dump(F,open(D+"rq3_findings.json","w"),indent=2)

# ---- print ----
print("="*66+"\nRQ3 — HUMAN vs LLM JUDGE  ({} annotators, {} turn ratings)\n".format(F["annotators"],len(tr))+"="*66)
print("\nTURN DIMENSIONS (1-5):")
print(f"  {'dim':<20}{'n':>4}{'human':>7}{'llm':>6}{'bias':>7}{'MAE':>6}{'±1%':>7}{'ρ':>7}")
for d,s in F["turn_numeric"].items():
    print(f"  {d:<20}{s['n']:>4}{s['human_mean']:>7}{s['llm_mean']:>6}{s['bias_llm_minus_human']:>+7}{s['MAE']:>6}{s['within_1_pct']:>7}{s['spearman']!s:>7}")
print("\nROUND DIMENSIONS (1-5):")
for d,s in F["round_numeric"].items():
    print(f"  {d:<20}{s['n']:>4}{s['human_mean']:>7}{s['llm_mean']:>6}{s['bias_llm_minus_human']:>+7}{s['MAE']:>6}{s['within_1_pct']:>7}{s['spearman']!s:>7}")
print("\nCATEGORICAL:")
u=F["unsupported_claim"]; print(f"  unsupported-claim: agree {u['agreement_pct']}% | kappa {u['kappa']} | human flags {u['human_flag_rate']}% vs LLM {u['llm_flag_rate']}%")
fb=F["fallacy_binary"]; print(f"  fallacy (any):     agree {fb['agreement_pct']}% | kappa {fb['kappa']} | human {fb['human_flag_rate']}% vs LLM {fb['llm_flag_rate']}%")
print(f"  moderator correct: {F['moderator_correct']['pct_correct']}% of {F['moderator_correct']['n']} interventions")
print("\nHUMAN CEILING (inter-annotator, turn dims): within-1% —")
for d,s in F["human_ceiling_turn"].items(): print(f"  {d:<20} {s['within_1_pct']}%  (MAE {s['MAE']}, {s['n_pairs']} pairs)")
print("\nKRIPPENDORFF'S α (interval; threshold 0.667):")
print(f"  {'dimension':<20}{'human-only':>12}{'human+LLM':>12}")
for d,s in F["krippendorff"].items():
    print(f"  {d:<20}{s['human_only']!s:>12}{s['human_plus_llm']!s:>12}")
print(f"\nMCQ preferred baseline: {F['mcq']['choices']}")
print(f"\nWrote {D}rq3_findings.json")
