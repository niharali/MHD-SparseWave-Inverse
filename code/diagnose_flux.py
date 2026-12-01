"""Evaluate the continuum residual on independent points for three discrete roots."""
from pathlib import Path
import csv
import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy import linalg,special
from spectral import nodes,pencil,solve,shape
from verify_spectrum import C,legacy_cloud

out=Path(__file__).resolve().parents[1]/"results"
z,w=special.roots_legendre(512)
m,d,k=C
b=.05
rows=[]
for n in [40,56,80,100]:
    y,D,_=nodes(n,"cheb")
    u,up=shape(y,d,"tanh")
    rho=np.exp(-b*y)
    q=[]
    for j,a in enumerate([rho*u*u-m,-2*rho*u,rho]):
        T=(D*a)@D-k*k*np.diag(a)
        if j==0:T+=np.diag(b*rho)
        q.append(T[1:-1,1:-1])
    rc=legacy_cloud(m,d,k,n)
    cc=solve(m,d,k,n=n)
    guesses=sorted(rc,key=lambda x:-x.imag)[:2] + [cc[cc.imag.argmax()]]
    for name,c in zip(["Interpolated flux, fastest","Interpolated flux, second","Expanded operator, fastest"],guesses):
        mats=q if name.startswith("Interpolated") else pencil(m,d,k,n=n)
        Q=mats[0]+c*mats[1]+c*c*mats[2]
        _,_,v=linalg.svd(Q)
        coeff=ch.chebfit(y,np.r_[0,v[-1,:].conj(),0],n)
        f=ch.chebval(z,coeff)
        fp=ch.chebval(z,ch.chebder(coeff))
        fpp=ch.chebval(z,ch.chebder(coeff,2))
        u,up=shape(z,d,"tanh")
        rho=np.exp(-b*z)
        A=rho*(u-c)**2-m
        Ap=rho*(2*(u-c)*up-b*(u-c)**2)
        term=[A*fpp,Ap*fp,-k*k*A*f,b*rho*f]
        norm=lambda g:np.sqrt(np.dot(w,abs(g)**2))
        rel=norm(sum(term))/sum(map(norm,term))
        tail=np.sum(abs(coeff[3*n//4:])**2)/np.sum(abs(coeff)**2)
        rows.append(dict(n_intervals=n,method=name,omega_growth=k*c.imag,
                         offgrid_relative_L2_residual=rel,upper_quarter_coeff_sq_fraction=tail))
with (out/"solver_flux_offgrid.csv").open("w",newline="") as f:
    dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
