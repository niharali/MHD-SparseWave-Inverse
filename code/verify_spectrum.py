"""Independent numerical checks for the forward and derivative operators.

Run using OPENBLAS_NUM_THREADS=1 python code/verify_spectrum.py.
All outputs are written next to the package under results/.
"""
from pathlib import Path
import csv
import json
from time import perf_counter
import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy import linalg, special
from spectral import nodes, pencil, solve, shape

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
C = (0.2833253729738181,0.1696627865384221,.6)
BETA = .05
LEVELS = [(.05,.15),(.05,.38),(.20,.26),(.35,.15),(.35,.38)]
WAVES = [.6,.8,1.,1.2,1.4,1.6]

def write(name, rows):
    with (OUT/name).open("w",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def leading(*args, **kwargs):
    c = solve(*args,**kwargs)
    return c[c.imag.argmax()]

def energy_sensitivity(m,d,k,n):
    """SVD nullvectors of corrected collocation pencil, independent off-grid diagnostics."""
    c = leading(m,d,k,n=n)
    y,D,D2 = nodes(n,"cheb")
    Q0,Q1,Q2 = pencil(m,d,k,n=n)
    Q = Q0+c*Q1+c*c*Q2
    left,s,Vh = linalg.svd(Q)
    r=Vh[-1,:].conj()
    ell=left[:,-1]
    coeff=ch.chebfit(y,np.r_[0,r,0],n)
    z, qw = special.roots_legendre(320)
    rho=np.exp(-BETA*z)
    U, Up=shape(z,d,'tanh')
    xi=ch.chebval(z,coeff)
    xp=ch.chebval(z,ch.chebder(coeff))
    xpp=ch.chebval(z,ch.chebder(coeff,2))
    H=abs(xp)**2+k*k*abs(xi)**2
    W=qw*rho*H; total=np.sum(W)
    mean=np.dot(W,U)/total
    variance=np.dot(W,(U-mean)**2)/total
    field_term=m*np.dot(qw,H)/total
    buoyancy_term=BETA*np.dot(qw*rho,abs(xi)**2)/total
    A=rho*(U-c)**2-m
    Ap=rho*(2*(U-c)*Up-BETA*(U-c)**2)
    terms=[A*xpp,Ap*xp,-k*k*A*xi,rho*BETA*xi]
    norm=lambda f: np.sqrt(np.dot(qw,abs(f)**2))
    residual=norm(sum(terms))/sum(map(norm,terms))
    rho=np.exp(-BETA*y)
    U,Up=shape(y,d,'tanh')
    Ud=-(y/d)*Up
    Udp=-(1-U**2)/d**2+2*y*U*(1-U**2)/d**3
    da_m=-np.ones_like(y); dap_m=np.zeros_like(y)
    da_d=2*rho*(U-c)*Ud
    dap_d=2*rho*((-BETA*(U-c)+Up)*Ud + (U-c)*Udp)
    adj=[]; centered=[]; rel=[]
    den=np.vdot(ell,(Q1+2*c*Q2)@r)
    for j,(a,ap) in enumerate([(da_m,dap_m),(da_d,dap_d)]):
        deriv=(a[:,None]*D2+ap[:,None]*D - k*k*np.diag(a))[1:-1,1:-1]
        adj.append(-np.vdot(ell,deriv@r)/den)
        h=1.e-5
        params=[m,d]
        lr=[]
        for delta in [-h,h]:
            p=params.copy();p[j]+=delta
            roots=solve(*p,k,n=n)
            lr.append(roots[np.argmin(abs(roots-c))])
        centered.append((lr[1]-lr[0])/(2*h))
        rel.append(abs(adj[-1]-centered[-1])/abs(centered[-1]))
    return dict(m=m,d=d,k=k,n_intervals=n,c_real=c.real,c_imag=c.imag,
                offgrid_relative_L2_residual=residual,energy_mean_velocity=mean,
                magnetic_term=field_term,buoyancy_term=buoyancy_term,weighted_variance=variance,
                error_real_energy_identity=abs(mean-c.real),
                error_squared_growth_identity=abs(variance-field_term-buoyancy_term-c.imag**2),
                adjoint_m_re=adj[0].real,adjoint_m_im=adj[0].imag,
                centered_m_re=centered[0].real,centered_m_im=centered[0].imag,relative_m_error=rel[0],
                adjoint_d_re=adj[1].real,adjoint_d_im=adj[1].imag,
                centered_d_re=centered[1].real,centered_d_im=centered[1].imag,relative_d_error=rel[1])

def legacy_cloud(m,d,k,n):
    y,D,_=nodes(n,"cheb")
    rho=np.exp(-BETA*y)
    U=np.tanh(y/d)
    q=[]
    for i,a in enumerate([rho*U**2-m,-2*rho*U,rho]):
        M=(D*a)@D-k*k*np.diag(a)
        if i==0:M+=np.diag(rho*BETA)
        q.append(M[1:-1,1:-1])
    I=np.eye(n-1);Z=np.zeros_like(I)
    return linalg.eigvals(np.block([[Z,I],[-q[0],-q[1]]]),np.block([[I,Z],[Z,q[2]]]))

def main():
    start=perf_counter()
    refs=[]
    for method in ["cheb","fv","interpolated_flux"]:
        for n in ([40,56,80,100] if method!="fv" else [40,80,112,160]):
            c=legacy_cloud(*C,n) if method=="interpolated_flux" else solve(*C,n=n,method=method)
            for order,w in enumerate(sorted(c,key=lambda w:-w.imag)[:2],1):
                refs.append(dict(method=method,n_intervals=n,rank_growth=order,
                                 c_real=w.real,c_imag=w.imag,
                                 omega_real=C[2]*w.real,omega_imag=C[2]*w.imag))
    write("solver_formulation_comparison.csv",refs)
    checks=[]
    for n in [40,56,80,100]:
        checks.append(energy_sensitivity(*C,n))
    for m,d,k in [(.08,.18,.8),(.16,.22,1.),(.24,.21,1.4),(.3,.24,.8)]:
        checks.append(energy_sensitivity(m,d,k,80))
    write("solver_energy_adjoint.csv",checks)
    limits=[]
    k=1.2;n=56
    for method in ["cheb","fv"]:
        n=56 if method=="cheb" else 112
        r=solve(0.,.2,k,n=n,method=method,amplitude=0.,offset=.3)
        for j in range(1,7):
            for sign in [-1,1]:
                target=.3+sign*np.sqrt(BETA)/np.sqrt(k*k+(j*np.pi/2)**2+BETA*BETA/4)
                v=r[np.argmin(abs(r-target))]
                limits.append(dict(test="internal wave",method=method,n_intervals=n,index=j,sign=sign,
                                   target_re=target,target_im=0.,abs_error=float(abs(v-target)),
                                   scaled_error=float(abs(v-target)/abs(target-.3))))
        r=solve(.16,.2,k,beta=0.,n=n,method=method,amplitude=0.,offset=.3)
        for sign in [-1,1]:
            target=.3+sign*.4
            near=r[abs(r-target)<.3]
            err=np.max(abs(target-near)) if len(near) else np.nan
            limits.append(dict(test="uniform Alfven cluster",method=method,n_intervals=n,index=0,sign=sign,
                               target_re=target,target_im=0.,abs_error=err,scaled_error=err/.4))
        base=leading(*C,n=n,method=method)
        shifted=leading(*C,n=n,method=method,offset=.3)
        err=abs(shifted-(base+.3))
        limits.append(dict(test="Galilean shift",method=method,n_intervals=n,index=0,sign=1,
                           target_re=base.real+.3,target_im=base.imag,abs_error=err,scaled_error=err/abs(base+.3)))
    write("solver_exact_checks.csv",limits)
    rows=[]
    for profile in ["tanh","erf","algebraic"]:
        for m,d in LEVELS:
            for k in WAVES:
                coarse=leading(m,d,k,profile=profile,n=56)
                fine=leading(m,d,k,profile=profile,n=80)
                fv=leading(m,d,k,profile=profile,n=112,method='fv')
                fv_hi=leading(m,d,k,profile=profile,n=160,method='fv')
                tol=.01
                rel=lambda x,y: abs(x-y)/max(abs(y),1.e-14)
                passed= bool(min(fine.imag,fv.imag)>.04 and rel(fine,fv)<=tol)
                holds= bool(passed and coarse.imag>.04 and fv_hi.imag>.04 and rel(coarse,fine)<=tol and rel(fv_hi,fv)<=tol)
                rows.append(dict(profile=profile,m=m,d=d,k=k,cheb56_re=coarse.real,cheb56_im=coarse.imag,
                                 cheb80_re=fine.real,cheb80_im=fine.imag,fv112_re=fv.real,fv112_im=fv.imag,
                                 fv160_re=fv_hi.real,fv160_im=fv_hi.imag,
                                 cheb_refinement_relative=rel(coarse,fine),fv_refinement_relative=rel(fv,fv_hi),
                                 cross_relative=rel(fine,fv),passed_pair=passed,passed_four=holds))
    write("solver_refinement_profiles.csv",rows)
    summary=dict(representative_case=C,number_refinement_cases=len(rows),
                 passed_pair=sum(r["passed_pair"] for r in rows),passed_four=sum(r["passed_four"] for r in rows),
                 checks=[checks[2]],by_profile={},elapsed_seconds=perf_counter()-start)
    for shape_name in ["tanh","erf","algebraic"]:
        rr=[r for r in rows if r["profile"]==shape_name]
        summary["by_profile"][shape_name]=dict(total=len(rr),passed_pair=sum(r["passed_pair"] for r in rr),passed_four=sum(r["passed_four"] for r in rr))
    (OUT/"solver_validation.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__ == "__main__":
    main()
