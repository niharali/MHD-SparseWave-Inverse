"""Reproduce the discretization and off-grid residual figure from solver CSVs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

out=Path(__file__).resolve().parents[1]/"results"
with (out/"solver_formulation_comparison.csv").open() as f: roots=list(csv.DictReader(f))
with (out/"solver_flux_offgrid.csv").open() as f: checks=list(csv.DictReader(f))
with (out/"solver_refinement_profiles.csv").open() as f: sweep=list(csv.DictReader(f))
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
fig,axs=plt.subplots(1,3,figsize=(7.2,2.48),layout="constrained")
colors=("#1b6d6a","#9b4a19","#364678")
for (method,label,marker),color in zip([("interpolated_flux","Interpolated flux","^"),("cheb","Expanded operator","o"),("fv","Finite volume","s")],colors):
    group=[r for r in roots if r["method"]==method and int(r["rank_growth"])==1]
    axs[0].plot([float(r["n_intervals"]) for r in group],[float(r["omega_imag"]) for r in group],color=color,marker=marker,fillstyle='none',ms=4,lw=1,label=label)
axs[0].set(ylim=(.333,.433),xlabel="Grid intervals",ylabel="Fastest growth rate")
axs[0].legend(fontsize=6,loc="center right",frameon=False)
for label,symbol,color in [("Interpolated flux, fastest","^",colors[0]),("Expanded operator, fastest","o",colors[1])]:
    rr=[r for r in checks if r["method"]==label]
    axs[1].semilogy([int(r["n_intervals"]) for r in rr],[float(r["offgrid_relative_L2_residual"]) for r in rr],color=color,marker=symbol,fillstyle="none",ms=4,lw=1)
axs[1].set(xlabel="Chebyshev intervals",ylabel="Relative off-grid residual")
for i,(profile,label) in enumerate([("tanh","Tanh"),("erf","Erf"),("algebraic","Algebraic")]):
    r=[x for x in sweep if x["profile"]==profile and x["passed_four"]=="True"]
    x=np.sort([100*float(v["cross_relative"]) for v in r])
    axs[2].step(x,np.arange(1,len(x)+1)/len(x),where="post",color=colors[i],label=label,lw=1.2)
axs[2].set(xscale="log",xlabel="Cross-solver difference (%)",ylabel="Cumulative fraction")
axs[2].legend(fontsize=6,frameon=False,loc="lower right")
for ax,L in zip(axs,"abc"):
    ax.annotate(L,(-.16,1.02),xycoords="axes fraction",fontweight="bold",fontsize=10)
    ax.tick_params(labelsize=7)
for fmt in ["png","svg","pdf"]: fig.savefig(out/f"solver_diagnostic.{fmt}",dpi=350)
