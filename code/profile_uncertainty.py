"""Assess shear-profile uncertainty by integrating three candidate likelihoods."""
from build_inverse_data import OUT,M,D,K,solve_case
from inverse_benchmark import Inverter,load_cases,dump_csv,quantile
from concurrent.futures import ProcessPoolExecutor
import os,itertools,json,gzip,csv
import numpy as np

FAMILIES=("tanh","erf","algebraic")
DESIGN=(0,1,4,5)
SEED=66311

def model_tables():
    result={"tanh":np.load(OUT/"model_grid.npz")}
    jobs=[(i,m,d,f,"grid") for f in FAMILIES[1:] for i,(m,d) in enumerate(itertools.product(M,D))]
    tables={f:np.full((len(M)*len(D),len(K)),np.nan+1j*np.nan) for f in FAMILIES[1:]}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("MHD_WORKERS","3"))) as pool:
        for obs in pool.map(solve_case,jobs,chunksize=5):
            i,_,_,f=obs[0][:4]; tables[f][i]=[complex(row[5],row[6]) for row in obs]
    for f,arr in tables.items():
        result[f]=dict(mg=M,dg=D,ks=K,omega=arr.reshape(len(M),len(D),len(K)))
        np.savez_compressed(OUT/f"model_grid_{f}.npz",**result[f])
    return result

def main():
    tables=model_tables()
    sd=np.array(json.loads((OUT/"inverse_summary.json").read_text())["scales"])
    inv={f:Inverter(t,sd) for f,t in tables.items()}
    params=inv["tanh"].pts; axes=[inv["tanh"].fm,inv["tanh"].fd]
    idx=inv["tanh"].indices; n=len(params)
    base={}
    for f in FAMILIES:
        _,_,fi,pred,q=inv[f]._candidate(DESIGN)
        base[f]=(fi,pred,q/sum(q))
    cases=load_cases(); ids=[i for i in range(32) if all(np.isfinite(cases[f,i][2]).all() for f in FAMILIES)]
    rng=np.random.default_rng(SEED)
    rows=[]
    for i in ids:
        for rep in range(12):
            noise=.02*sd*(rng.normal(size=len(K))+1j*rng.normal(size=len(K)))
            for true in FAMILIES:
                m,d,z=cases[true,i]; y=((z+noise)/sd)[list(DESIGN)]
                chi={f:np.sum(np.abs(base[f][1]-y)**2,axis=1)/.02**2 for f in FAMILIES}
                floor=min(np.min(a) for a in chi.values()); weighted={}
                for f in FAMILIES:
                    fi,pred,q=base[f]
                    a=np.zeros(n); a[fi]=np.exp(-.5*(chi[f]-floor))*q
                    weighted[f]=a
                total=sum(weighted.values())
                options=[("fixed tanh",weighted["tanh"]),("known profile",weighted[true]),("three-profile mixture",total)]
                for label,p in options:
                    if not p.sum(): raise ValueError("posterior underflow")
                    w=p/p.sum(); pm=np.bincount(idx[0],weights=w,minlength=len(axes[0])); pd=np.bincount(idx[1],weights=w,minlength=len(axes[1]))
                    rows.append(dict(profile=true,case_id=i,rep=rep,method=label,
                                     abs_error_m=abs(m-w@params[:,0]),abs_error_d=abs(d-w@params[:,1]),
                                     cover_m=quantile(axes[0],pm,.05)<=m<=quantile(axes[0],pm,.95),
                                     cover_d=quantile(axes[1],pd,.05)<=d<=quantile(axes[1],pd,.95),
                                     width_m=quantile(axes[0],pm,.95)-quantile(axes[0],pm,.05),
                                     width_d=quantile(axes[1],pd,.95)-quantile(axes[1],pd,.05),
                                     true_profile_mass_if_mixture=weighted[true].sum()/total.sum()))
    dump_csv(OUT/"profile_uncertainty_estimates.csv",rows)
    summary=[]
    for f in FAMILIES:
        for method in ("fixed tanh","known profile","three-profile mixture"):
            sub=[r for r in rows if r["method"]==method and r["profile"]==f]
            rec=dict(profile=f,method=method,n_cases=len(ids),n_rows=len(sub))
            for k in ("abs_error_m","abs_error_d","cover_m","cover_d","width_m","width_d","true_profile_mass_if_mixture"):
                rec[k]=float((np.mean if k.startswith("cover_") else np.median)([r[k] for r in sub]))
            summary.append(rec)
    dump_csv(OUT/"profile_uncertainty_summary.csv",summary)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
