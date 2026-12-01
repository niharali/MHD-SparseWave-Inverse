"""Fixed-hidden-layer neural trial space and direct inversion on a paired pilot."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.linalg import svd
from scipy.optimize import least_squares, minimize
from spectral import mode

OUT = Path(__file__).resolve().parents[1] / 'results'
OUT.mkdir(exist_ok=True)
K = np.array([0.6, 1.0, 1.4])
LOW = [.04, .13]
HIGH = [.42, .52]
BETA = .05
RES_SCALE = .03

def features(y, slopes, centers):
    y = y[:, None]
    t = np.tanh(slopes * (y - centers))
    dt = slopes*(1-t*t)
    d2t = -2*slopes*t*dt
    wall = 1-y*y
    return (wall*t, wall*dt-2*y*t, wall*d2t-4*y*dt-2*t)

def trial_space(seed):
    rng = np.random.default_rng(seed)
    y = -1 + (np.arange(52)+.5)*2/52
    yv = -1 + (np.arange(103)+.5)*2/103
    slopes = rng.uniform(1.2,11.,24)
    centers = rng.uniform(-1,1,24)
    tr = features(y, slopes, centers)
    va = features(yv, slopes, centers)
    _,s,vh = svd(np.sqrt(2*np.exp(-BETA*y)/len(y))[:,None]*tr[0], full_matrices=False)
    keep = s > s[0]*1e-8
    coeff = vh[keep].T/s[keep]
    return (y, [a@coeff for a in tr]), (yv, [a@coeff for a in va])

def matrix(space,m,d,k,c):
    y,(f,fp,fpp)=space
    u=np.tanh(y/d)
    rho=np.exp(-BETA*y)
    a=rho*(u-c)**2-m
    ap=rho*(2*(u-c)*(1-u*u)/d-BETA*(u-c)**2)
    return (a[:,None]*fpp+ap[:,None]*fp+(rho*BETA-k*k*a)[:,None]*f)*np.sqrt(2/len(y))

def nn_fit(obs,sigma,seed):
    tr,va = trial_space(seed)
    def evaluate(x, check=False):
        m,d=x[:2]
        w=obs+sigma*(x[2:5]+1j*x[5:8])
        residuals=[]
        for k,wi in zip(K,w):
            a=matrix(tr,m,d,k,wi/k)
            if check:
                _,_,vh=svd(a,full_matrices=False)
                v=vh[-1].conj()
                # Fix a reproducible global phase at the maximum-amplitude training site.
                anchor=tr[1][0]@v
                v*=np.exp(-1j*np.angle(anchor[np.argmax(abs(anchor))]))
                residuals.append(np.linalg.norm(matrix(va,m,d,k,wi/k)@v))
            else:
                residuals.append(svd(a,compute_uv=False)[-1]/RES_SCALE)
        return np.asarray(residuals) if check else np.r_[residuals,x[2:]]
    # For a simple smallest singular value, ds = Re(u* (dR) v).
    def objective(x):
        m,d=x[:2]
        w=obs+sigma*(x[2:5]+1j*x[5:8])
        y,(f,fp,fpp)=tr
        rho=np.exp(-BETA*y)
        u=np.tanh(y/d); uy=(1-u*u)/d
        ud=-y*uy/d
        uyd=-uy/d-2*u*ud/d
        val=.5*float(x[2:]@x[2:]); grad=np.r_[0.,0.,x[2:].copy()]
        for j,(k,wi) in enumerate(zip(K,w)):
            c=wi/k; h=u-c
            mat=matrix(tr,m,d,k,c)
            us,ss,vs=svd(mat,full_matrices=False)
            sm=ss[-1]; v=vs[-1].conj(); l=us[:,-1]
            Z=(fpp-k*k*f)@v; W=fp@v
            norm=np.sqrt(2/len(y))
            def proj(a,b):return np.vdot(l,norm*(a*Z+b*W))
            dmag=proj(-1,0); dth=proj(2*rho*h*ud,2*rho*(ud*uy+h*uyd-BETA*h*ud))
            dc=proj(-2*rho*h,2*rho*(BETA*h-uy))*sigma[j]/k
            val+=.5*(sm/RES_SCALE)**2
            grad[[0,1,2+j,5+j]]+=(sm/RES_SCALE**2)*np.real([dmag,dth,dc,1j*dc])
        return val,grad
    fit=minimize(objective,[.20,.29,0,0,0,0,0,0],jac=True,method='L-BFGS-B',
                 bounds=list(zip(LOW+[-4]*6,HIGH+[4]*6)),options={'maxiter':400,'ftol':1e-10,'gtol':1e-7})
    return *fit.x[:2],float(np.mean(evaluate(fit.x,True))),int(fit.nfev),bool(fit.success),float(fit.fun)

def run():
    rng=np.random.default_rng(55301)
    coords=np.column_stack((rng.uniform(.055,.18,8),rng.uniform(.155,.245,8)))
    rows=[]
    for i,(m,d) in enumerate(coords):
        obs0=np.array([mode(m,d,k,method='fv',n=160) for k in K])
        check=np.array([mode(m,d,k,n=72) for k in K])
        if not np.isfinite(obs0+check).all() or np.max(abs(check-obs0)/abs(obs0))>.01:
            raise ValueError(f'Pilot cross-solver mismatch in case {i}')
        sigma=.02*np.maximum(abs(obs0),.05)
        obs=obs0+sigma*(rng.normal(size=3)+1j*rng.normal(size=3))
        sc=.02*np.maximum(abs(obs),.05)
        def res(x):
            freq=np.array([mode(*x,k,n=48,min_growth=.04) for k in K])
            err=np.where(np.isfinite(freq),(freq-obs)/sc,50+50j)
            return np.r_[err.real,err.imag]
        fit=least_squares(res,[.20,.29],bounds=(LOW,HIGH),max_nfev=70)
        rows.append((i,m,d,'direct',0,*fit.x,np.nan,fit.nfev,fit.success,fit.cost))
        for seed in [17,23,47]:
            rows.append((i,m,d,'neural',seed,*nn_fit(obs,sc,seed)))
    with (OUT/'neural_pilot.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow('case,m,d,method,feature_seed,m_hat,d_hat,validation_residual,nfev,success,cost'.split(','));wr.writerows(rows)
    result={}
    for method in ('direct','neural'):
        rr=[r for r in rows if r[3]==method]
        result[method]={'fits':len(rr),'completed':sum(int(r[9]) for r in rr),
          'median_abs_m':float(np.median([abs(r[5]-r[1]) for r in rr])),
          'median_abs_d':float(np.median([abs(r[6]-r[2]) for r in rr])),
          'median_validation_residual':float(np.median([r[7] for r in rr])) if method=='neural' else None}
    (OUT/'neural_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=='__main__':
    run()
