"""Prior-based acquisition and direct inversion of cross-checked complex frequencies."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import csv
import gzip
import itertools
import json
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "results"
BUDGETS=(1,2,4,6)
NOISE_SEED=517022
REPEATS=12


def fine_grid(model, n=81):
    """Bilinear frequency map; cells with an unresolved corner carry no prediction."""
    mg,dg=model["mg"],model["dg"]
    fm=np.linspace(mg[0],mg[-1],n)
    fd=np.linspace(dg[0],dg[-1],n)
    p=np.stack(np.meshgrid(fm,fd,indexing="ij"),axis=-1).reshape(-1,2)
    fine=RegularGridInterpolator((mg,dg),model["omega"])(p)
    return p,fine


def design_order(model,scales):
    z=model["omega"]; mg,dg=model["mg"],model["dg"]; ks=model["ks"]
    jac=np.stack(np.gradient(z,mg,dg,axis=(0,1)),axis=-1)
    jac*=np.array([np.ptp(mg),np.ptp(dg)])/scales[:,None]
    valid=np.isfinite(jac).all(axis=(-1,-2))
    ju=jac[valid]
    chosen={}; records=[]
    for b in BUDGETS:
        for indices in itertools.combinations(range(len(ks)),b):
            j=ju[:,indices]
            fisher=np.einsum("nki,nkj->nij",j.conj(),j).real
            score=np.median(np.linalg.slogdet(fisher)[1])
            records.append(dict(budget=b,indices=" ".join(str(i) for i in indices),
                                wavenumbers=" ".join(f"{ks[i]:.1f}" for i in indices),
                                median_logdet=float(score),grid_nodes=int(valid.sum())))
        candidates=[r for r in records if r["budget"]==b]
        best=max(candidates,key=lambda r:r["median_logdet"])
        chosen[b]=tuple(int(i) for i in best["indices"].split())
    return chosen,records


def quantile(axis,p,alpha):
    return axis[min(len(axis)-1,np.searchsorted(np.cumsum(p),alpha))]


class Inverter:
    def __init__(self, model,scales):
        self.scales=scales
        self.pts,self.fine=fine_grid(model)
        self.coarse=np.stack(np.meshgrid(model["mg"],model["dg"],indexing="ij"),axis=-1).reshape(-1,2)
        self.cpred=model["omega"].reshape(-1,len(scales))
        self.fm=np.unique(self.pts[:,0]); self.fd=np.unique(self.pts[:,1])
        self.indices=np.indices((len(self.fm),len(self.fd))).reshape(2,-1)
        self.cache={}

    def _candidate(self,ix):
        if ix not in self.cache:
            coarse_z=self.cpred[:,ix]; fine_z=self.fine[:,ix]
            co=np.flatnonzero(np.isfinite(coarse_z).all(axis=1))
            fi=np.flatnonzero(np.isfinite(fine_z).all(axis=1))
            fidx=self.indices[:,fi]
            quadrature=np.ones(len(fi))
            for i,axis in enumerate((self.fm,self.fd)):
                quadrature[(fidx[i]==0)|(fidx[i]==len(axis)-1)]*=.5
            self.cache[ix]=(co,coarse_z[co]/self.scales[list(ix)],
                            fi,fine_z[fi]/self.scales[list(ix)],quadrature)
        return self.cache[ix]

    def estimate(self,ix,obs,level):
        co,cz,fi,fz,q=self._candidate(ix)
        scaled=obs[list(ix)]/self.scales[list(ix)]
        cr=np.sum(np.abs(cz-scaled)**2,axis=1)
        fr=np.sum(np.abs(fz-scaled)**2,axis=1)
        params=self.pts[fi]; ids=self.indices[:,fi]; best=int(np.argmin(fr))
        coarse=self.coarse[co[np.argmin(cr)]]
        probs=np.exp(-.5*(fr-fr[best])/max(level,1e-6)**2)*q
        probs/=probs.sum()
        mean=probs@params
        pm=np.bincount(ids[0],weights=probs,minlength=len(self.fm))
        pd=np.bincount(ids[1],weights=probs,minlength=len(self.fd))
        return (*coarse,*params[best],*mean,float(probs@np.sqrt(params[:,0])),
                quantile(self.fm,pm,.05),quantile(self.fm,pm,.95),
                quantile(self.fd,pd,.05),quantile(self.fd,pd,.95))


def dump_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def load_cases():
    data=list(csv.DictReader(open(OUT/"inverse_cases.csv",encoding="utf-8")))
    cases={}
    for r in data:
        key=(r["profile"],int(r["case_id"]))
        if key not in cases: cases[key]=(float(r["m"]),float(r["d"]),[])
        cases[key][2].append(complex(float(r["true_re"]),float(r["true_im"])))
    return {key:(m,d,np.asarray(z)) for key,(m,d,z) in cases.items()}


def run_estimates(model,chosen,inv):
    rng=np.random.default_rng(NOISE_SEED); cases=load_cases()
    allrows=[]; availability={}
    for (profile,cid),(m,d,z) in cases.items():
        avail=int(np.isfinite(z).sum())
        availability.setdefault(profile,[]).append(avail)
        if avail!=len(z): continue
        levels=(0.,.01,.02,.05) if profile=="tanh" else (.02,)
        for level in levels:
            for rep in range(REPEATS if level else 1):
                noise=(rng.normal(size=6)+1j*rng.normal(size=6))*level*inv.scales
                obs=z+noise
                permutation=rng.permutation(6)
                for budget in BUDGETS:
                    designs={"D-optimal":chosen[budget]}
                    if profile=="tanh" and level==.02:
                        designs.update({"uniform":(2,) if budget==1 else tuple(np.rint(np.linspace(0,5,budget)).astype(int)),
                                        "random":tuple(sorted(permutation[:budget]))})
                    elif profile!="tanh" and budget!=4: continue
                    computed={}
                    for ds,ix in designs.items():
                        if ix not in computed: computed[ix]=inv.estimate(ix,obs,level)
                        val=computed[ix]
                        allrows.append((profile,cid,m,d,level,rep,budget,ds,"".join(str(j) for j in ix),*val))
    fields=("profile","case_id","m","d","noise","replicate","budget","design","index_set",
            "grid_m","grid_d","fine_m","fine_d","post_m","post_d","post_B",
            "q05_m","q95_m","q05_d","q95_d")
    with gzip.open(OUT/"inverse_estimates.csv.gz","wt",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(fields); w.writerows(allrows)
    return allrows,availability


def summarize(rows,availability,model,chosen,reftime):
    groups={}
    for row in rows:
        key=(row[0],row[4],row[6],row[7])
        groups.setdefault(key,[]).append(row)
    summary=[]
    for (profile,level,b,ds),gr in groups.items():
        t=np.array([[r[i] for i in [1,2,3,*range(9,20)]] for r in gr],float)
        cid,m,d,gm,gd,fm,fd,pm,pd,pb,lo_m,hi_m,lo_d,hi_d=t.T
        for method,est_m,est_d,est_B in [
            ("midpoint",np.full_like(m,.2),np.full_like(d,.265),np.full_like(m,np.sqrt(.2))),
            ("grid",gm,gd,np.sqrt(gm)),("interpolated",fm,fd,np.sqrt(fm)),
            ("posterior mean",pm,pd,pb)]:
            err=np.stack((np.abs(m-est_m),np.abs(d-est_d),np.abs(np.sqrt(m)-est_B)),axis=1)
            stats=dict(profile=profile,noise=level,budget=b,design=ds,method=method,
                       n_cases=len(np.unique(cid)),n_realizations=len(gr),
                       median_abs_m=np.median(err[:,0]),median_abs_d=np.median(err[:,1]),median_abs_B=np.median(err[:,2]),
                       p90_abs_m=np.quantile(err[:,0],.9),p90_abs_d=np.quantile(err[:,1],.9),
                       rmse_m=np.sqrt(np.mean(err[:,0]**2)),rmse_d=np.sqrt(np.mean(err[:,1]**2)),
                       bias_m=np.mean(est_m-m),bias_d=np.mean(est_d-d))
            if method=="posterior mean" and level>0:
                stats.update(coverage90_m=np.mean((lo_m<=m)&(m<=hi_m)),coverage90_d=np.mean((lo_d<=d)&(d<=hi_d)),
                             median_width90_m=np.median(hi_m-lo_m),median_width90_d=np.median(hi_d-lo_d))
            else: stats.update(coverage90_m=None,coverage90_d=None,median_width90_m=None,median_width90_d=None)
            summary.append(stats)
    dump_csv(OUT/"inverse_summary.csv",summary)
    info=dict(case_counts={p:len(a) for p,a in availability.items()},
              complete_case_counts={p:sum(x==6 for x in a) for p,a in availability.items()},
              retained_mode_counts={p:sum(a) for p,a in availability.items()},
              lookup_modes=int(np.isfinite(model["omega"]).sum()),total_lookup_modes=model["omega"].size,
              design={b:model["ks"][list(ix)].tolist() for b,ix in chosen.items()},
              scales=np.maximum(.05,np.nanmedian(np.abs(model["omega"]),axis=(0,1))).tolist(),
              seconds=time.perf_counter()-reftime)
    (OUT/"inverse_summary.json").write_text(json.dumps(info,indent=2))
    return summary,info


def figures(summary):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.0),constrained_layout=True)
    for ax,f,label in zip(axes,["median_abs_m","median_abs_d"],[r"Median absolute error in $m$",r"Median absolute error in $d$"]):
        for method,color,mark in [("midpoint","0.4","x"),("grid","#d77800","^"),("interpolated","#633d8c","s"),("posterior mean","#00766c","o")]:
            a=sorted([r for r in summary if r["profile"]=="tanh" and r["noise"]==.02 and r["design"]=="D-optimal" and r["method"]==method],key=lambda r:r["budget"])
            ax.plot([r["budget"] for r in a],[r[f] for r in a],label=method,color=color,marker=mark,ms=4)
        ax.set(xticks=BUDGETS,xlabel="Number of complex frequencies",ylabel=label)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False,fontsize=8)
    for ext in ("png","svg","pdf"): fig.savefig(OUT/("inverse_comparison."+ext),dpi=300)
    plt.close(fig)


def main():
    start=time.perf_counter()
    model=np.load(OUT/"model_grid.npz")
    scales=np.maximum(.05,np.nanmedian(np.abs(model["omega"]),axis=(0,1)))
    inv=Inverter(model,scales); chosen,records=design_order(model,scales)
    dump_csv(OUT/"design_scores.csv",records)
    rows,availability=run_estimates(model,chosen,inv)
    summary,info=summarize(rows,availability,model,chosen,start)
    figures(summary); print(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
