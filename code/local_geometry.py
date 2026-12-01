"""Branch-checked finite-difference local geometry across complete synthetic cases."""
import os
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scipy.special import ndtr
from inverse_benchmark import OUT,load_cases,dump_csv
from spectral import mode

def case_geometry(item):
    cid,m,d,z,scales=item
    ks=np.linspace(.6,1.6,6); span=np.array([.3,.23])
    # Differentiate in coordinates of unit prior width, halving h as a branch smoothness check.
    jac=[]
    for h in (.0005,.00025):
        deriv=[]
        for axis in (0,1):
            plus=np.array([m,d]); minus=plus.copy()
            plus[axis]+=span[axis]*h; minus[axis]-=span[axis]*h
            wp=np.array([mode(*plus,k,n=80,method="cheb") for k in ks]); wm=np.array([mode(*minus,k,n=80,method="cheb") for k in ks])
            deriv.append((wp-wm)/(2*h*.02*scales))
        jac.append(np.column_stack(deriv))
    first,J=jac; out=[]
    if not np.isfinite(J).all() or not np.isfinite(first).all(): return []
    ratio=np.linalg.norm(first-J)/np.linalg.norm(J)
    if ratio>.005: return []
    for indices in ((5,),(0,5),(0,1,4,5),tuple(range(6))):
        j=J[list(indices)]; mat=np.vstack([j.real,j.imag])
        u,s,vh=np.linalg.svd(mat,full_matrices=False)
        cross=np.dot(mat[:,0],mat[:,1])/np.prod(np.linalg.norm(mat,axis=0))
        slope=span[1]*vh[-1,1]/(span[0]*vh[-1,0])
        out.append(dict(case_id=cid,m=m,d=d,budget=len(indices),sigma_min=s[-1],sigma_max=s[0],condition=s[0]/s[-1],
                        cosine=cross,weak_slope=slope,step_check=ratio))
    return out

def main():
    cases=load_cases(); info=json.loads((OUT/"inverse_summary.json").read_text()); scales=np.array(info["scales"])
    work=[(i,m,d,z,scales) for (p,i),(m,d,z) in cases.items() if p=="tanh" and np.isfinite(z).all()]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("MHD_WORKERS","3"))) as pool:
        rows=[r for result in pool.map(case_geometry,work,chunksize=2) for r in result]
    dump_csv(OUT/"local_geometry.csv",rows)
    stats={}
    for budget in (1,2,4,6):
        sub=[r for r in rows if r["budget"]==budget]
        stats[budget]={k:float(np.median([r[k] for r in sub])) for k in ("sigma_min","sigma_max","condition","cosine","weak_slope")}
        stats[budget]["cases"]=len(sub)
    (OUT/"local_geometry.json").write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))

if __name__=="__main__":main()
