"""Paired uncertainty on estimator contrasts and a finite-library ambiguity search."""
from pathlib import Path
import gzip
import csv
import json
import numpy as np
from scipy.spatial.distance import cdist
from inverse_benchmark import BUDGETS, dump_csv, load_cases

OUT=Path(__file__).resolve().parents[1]/"results"
BOOT_SEED=8319
N_BOOT=2000

def boot_contrast(x,y,indices):
    # index whole parameter cases and retain the paired twelve noise repeats
    diff=[np.median(x[ix,:])-np.median(y[ix,:]) for ix in indices]
    lo,hi=np.quantile(diff,[.025,.975])
    return [float(np.median(x)-np.median(y)),float(lo),float(hi)]

def main():
    report=json.loads((OUT/"inverse_summary.json").read_text())
    ks=[.6,.8,1.,1.2,1.4,1.6]
    des={int(k):[int(np.argmin(abs(np.array(ks)-s))) for s in v] for k,v in report["design"].items()}
    scales=np.array(report["scales"])*.02
    cases=load_cases()
    ids=np.array([i for (p,i),(_,_,w) in cases.items() if p=="tanh" and np.isfinite(w).all()])
    points=np.array([cases["tanh",i][:2] for i in ids])
    omega=np.array([cases["tanh",i][2] for i in ids])
    # Both parameters must be separated by at least 1/4 of the stated design domain.
    sep=(abs(points[:,0,None]-points[None,:,0])>=.075)&(abs(points[:,1,None]-points[None,:,1])>=.0575)
    records=[]
    for b in BUDGETS:
        z=(omega/scales)[:,des[b]]; x=np.c_[z.real,z.imag]; dist=cdist(x,x)
        dist[~sep]=np.inf
        for i in range(len(ids)):
            j=int(np.argmin(dist[i]))
            records.append(dict(budget=b,case_id=int(ids[i]),partner_id=int(ids[j]),m=points[i,0],d=points[i,1],
                                partner_m=points[j,0],partner_d=points[j,1],distance=float(dist[i,j])))
    dump_csv(OUT/"separated_pairs.csv",records)
    amb={}
    for b in BUDGETS:
        rr=[r for r in records if r["budget"]==b]
        strongest=min(rr,key=lambda r:r["distance"])
        amb[b]=dict(cases=len(rr),within_one_noise_unit=sum(r["distance"]<=1 for r in rr),within_two_noise_units=sum(r["distance"]<=2 for r in rr),
                    example=strongest)
    allrows=list(csv.DictReader(gzip.open(OUT/"inverse_estimates.csv.gz","rt")))
    rows=[r for r in allrows if r["profile"]=="tanh" and float(r["noise"])==.02]
    def errors(method,param,design,budget):
        a=np.full((len(ids),12),np.nan)
        lookup={c:i for i,c in enumerate(ids)}
        for r in rows:
            if r["design"]!=design or int(r["budget"])!=budget:continue
            truth=float(r[param]); hat=float(r[f"{method}_{param}"]) if method!="mid" else (.2 if param=="m" else .265)
            a[lookup[int(r["case_id"])],int(r["replicate"])]=abs(truth-hat)
        return a
    rng=np.random.default_rng(BOOT_SEED); ix=rng.integers(0,len(ids),size=(N_BOOT,len(ids)))
    contrast={}
    for tag,first,second in [
        ("posterior_minus_midpoint",("post","D-optimal",4),("mid","D-optimal",4)),
        ("posterior_minus_coarse_mle",("post","D-optimal",4),("grid","D-optimal",4)),
        ("designed_minus_random",("post","D-optimal",4),("post","random",4)),
        ("six_minus_one",("post","D-optimal",6),("post","D-optimal",1))]:
        contrast[tag]={p:boot_contrast(errors(first[0],p,*first[1:]),errors(second[0],p,*second[1:]),ix) for p in ("m","d")}
    matching_ids=[int(i) for i in ids if ("erf",i) in cases and all(np.isfinite(cases[p,i][2]).all() for p in ("erf","algebraic"))]
    profile_summary=[]
    for p in ("tanh","erf","algebraic"):
        r=[v for v in allrows if v["profile"]==p and v["design"]=="D-optimal" and int(v["budget"])==4 and float(v["noise"])==.02 and int(v["case_id"]) in matching_ids]
        for param in ("m","d"):
            par=np.array([float(v[param]) for v in r]); est=np.array([float(v["post_"+param]) for v in r]); l=np.array([float(v["q05_"+param]) for v in r]); h=np.array([float(v["q95_"+param]) for v in r])
            profile_summary.append(dict(profile=p,parameter=param,n_cases=len(matching_ids),n_realizations=len(r),coverage=np.mean((l<=par)&(h>=par)),bias=np.mean(est-par),median_abs_error=np.median(abs(est-par)),median_width=np.median(h-l)))
    dump_csv(OUT/"profile_mismatch_common_cohort.csv",profile_summary)
    info=dict(ambiguity=amb,paired_contrasts=contrast,mismatch_common_cases=matching_ids,bootstrap_seed=BOOT_SEED,repeats=N_BOOT)
    (OUT/"ambiguity_summary.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))

if __name__=="__main__": main()
