"""Refine the model table and repeat four-mode estimates on identical observations."""
from build_inverse_data import OUT, M, D, K, solve_case
from inverse_benchmark import (BUDGETS,REPEATS,NOISE_SEED,Inverter,load_cases,dump_csv)
from concurrent.futures import ProcessPoolExecutor
from itertools import product,chain
import os,csv,json,gzip
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def refine(model):
    mg=np.linspace(M[0],M[-1],41); dg=np.linspace(D[0],D[-1],41)
    z=np.full((41,41,len(K)),np.nan+1j*np.nan)
    z[::2,::2]=model["omega"]
    jobs=[(i*41+j,m,d,"tanh","grid") for i,m in enumerate(mg) for j,d in enumerate(dg) if i%2 or j%2]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("MHD_WORKERS","3"))) as pool:
        for obs in pool.map(solve_case,jobs,chunksize=4):
            i,j=divmod(obs[0][0],41); z[i,j]=[complex(r[5],r[6]) for r in obs]
    np.savez_compressed(OUT/"model_grid_refined.npz",mg=mg,dg=dg,ks=K,omega=z)
    return dict(mg=mg,dg=dg,ks=K,omega=z)


def main():
    initial=np.load(OUT/"model_grid.npz"); refined=refine(initial)
    scales=np.maximum(.05,np.nanmedian(np.abs(initial["omega"]),axis=(0,1)))
    cases=load_cases(); ix=(0,1,4,5)
    rng=np.random.default_rng(NOISE_SEED); component=[]; est=[]; metrics=[]
    ref=Inverter(refined,scales)
    interpolators={n:RegularGridInterpolator((model["mg"],model["dg"]),model["omega"]) for n,model in ((21,initial),(41,refined))}
    for (p,i),(m,d,w) in cases.items():
        if p!="tanh" or not np.isfinite(w).all():continue
        for n,model in interpolators.items():
            pred=model([[m,d]])[0]
            for j in range(6):
                component.append(dict(n=n,case_id=i,k=K[j],relative_error=float(abs((pred[j]-w[j])/w[j])),
                                      noise_units_2pct=float(abs(pred[j]-w[j])/(.02*scales[j]))))
        for lev in (0.,.01,.02,.05):
            for rep in range(REPEATS if lev else 1):
                obs=w+(rng.normal(size=6)+1j*rng.normal(size=6))*lev*scales
                rng.permutation(6)
                if lev==.02:
                    val=ref.estimate(ix,obs,lev)
                    est.append(dict(case=i,rep=rep,m=m,d=d,m_hat=val[4],d_hat=val[5],q05_m=val[7],q95_m=val[8],q05_d=val[9],q95_d=val[10]))
    dump_csv(OUT/"forward_interpolation_errors.csv",component); dump_csv(OUT/"refined_four_mode_estimates.csv",est)
    for n in (21,41):
        vals=np.array([r["relative_error"] for r in component if r["n"]==n]); norm=np.array([r["noise_units_2pct"] for r in component if r["n"]==n])
        metrics.append(dict(n=n,matched=int(np.isfinite(vals).sum()),total=len(vals),
                            med=np.nanmedian(vals),p90=np.nanquantile(vals,.9),max=np.nanmax(vals),
                            noise_units_med=np.nanmedian(norm),noise_units_p90=np.nanquantile(norm,.9)))
    out={"forward_error":metrics}
    for p in ("m","d"):
        err=[abs(r[p]-r[p+"_hat"]) for r in est]
        out[p]=dict(median_abs_error=np.median(err),coverage90=np.mean([r["q05_"+p]<=r[p]<=r["q95_"+p] for r in est]))
    (OUT/"inverse_refinement.json").write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))


if __name__=="__main__": main()
