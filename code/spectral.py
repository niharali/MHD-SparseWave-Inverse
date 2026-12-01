"""Dimensionless magnetized shear-layer forward problem on [-1,1]."""
from functools import lru_cache
import numpy as np
from scipy import linalg, special

@lru_cache(maxsize=32)
def nodes(n, method):
    if method == "cheb":
        y = np.cos(np.pi * np.arange(n + 1) / n)
        weights = (-1.)**np.arange(n+1)
        weights[[0,-1]] *= 2
        D = (weights[:,None] / weights) / (y[:,None] - y + np.eye(n+1))
        D -= np.diag(D.sum(axis=1))
        return y, D, D @ D
    if method == "fv":
        return np.linspace(-1, 1, n+1), None, None
    raise ValueError("method must be cheb or fv")

def shape(y,d,profile):
    s = y / d
    if profile == "tanh":
        t = np.tanh(s)
        return t, (1 - t*t)/d
    if profile == "erf":
        return special.erf(np.sqrt(np.pi)*s/2), np.exp(-np.pi*s*s/4)/d
    if profile in ("algebraic","alg"):
        return s/np.sqrt(1+s*s), (1+s*s)**-1.5/d
    raise ValueError("unknown shear profile")

def pencil(m,d,k,profile="tanh",beta=.05,n=56,method="cheb",amplitude=1.,offset=0.):
    """Return Q0,Q1,Q2 for phase-speed polynomial; closed walls are eliminated."""
    y, D, D2 = nodes(n, method)
    def coeff(x):
        f, fp = shape(x,d,profile)
        u = offset + amplitude*f
        du = amplitude*fp
        rho = np.exp(-beta*x)
        aa = (rho*u*u-m,-2*rho*u,rho)
        ad = (rho*(2*u*du-beta*u*u),-2*rho*(du-beta*u),-beta*rho)
        return aa,ad,rho
    a, ap, rho = coeff(y)
    q = []
    if method == "fv":
        faces = coeff((y[1:]+y[:-1])/2)[0]
        h = 2/n
    for j in range(3):
        if method == "cheb":
            G = a[j][:, None]*D2 + ap[j][:,None]*D
            G = G[1:-1,1:-1].copy()
        else:
            b = faces[j]/(h*h)
            G = np.diag(-b[1:]-b[:-1]) + np.diag(b[1:-1],1) + np.diag(b[1:-1],-1)
        idx = np.diag_indices(n-1)
        G[idx] -= k*k*a[j][1:-1]
        if j == 0:
            G[idx] += rho[1:-1]*beta
        q.append(G)
    return q

def solve(m,d,k,profile="tanh",beta=.05,n=56,method="cheb",amplitude=1.,offset=0.):
    """All finite phase speeds after linearizing the polynomial in standard form."""
    q0,q1,q2 = pencil(m,d,k,profile,beta,n,method,amplitude,offset)
    M = np.zeros((2*(n-1),2*(n-1)))
    M[:n-1,n-1:] = np.eye(n-1)
    M[n-1:,:] = linalg.solve(q2, -np.hstack((q0,q1)),check_finite=False)
    w = linalg.eigvals(M,check_finite=False,overwrite_a=True)
    return w[np.isfinite(w)]

def mode(m,d,k,profile="tanh",beta=.05,n=56,method="cheb",min_growth=.04):
    """Frequency of fastest mode above phase-growth censoring threshold."""
    c = solve(m,d,k,profile,beta,n,method)
    cmax = c[np.argmax(c.imag)]
    return k*cmax if cmax.imag > min_growth else complex(np.nan,np.nan)
