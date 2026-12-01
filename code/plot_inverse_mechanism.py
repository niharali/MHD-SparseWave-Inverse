"""Figures of likelihood overlap and marginal uncertainty under profile mismatch."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from inverse_benchmark import OUT,load_cases
from scipy.special import ndtr

def main():
    meta=json.loads((OUT/"inverse_summary.json").read_text())
    search=json.loads((OUT/"ambiguity_summary.json").read_text())["ambiguity"]
    cases=load_cases()
    strongest=search["6"]["example"]
    a=cases["tanh",strongest["case_id"]]; b=cases["tanh",strongest["partner_id"]]
    z=a[2]-b[2]; sd=.02*np.array(meta["scales"])
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(7.6,2.95),constrained_layout=True)
    ks=np.linspace(.6,1.6,6); dx=.033
    axes[0].bar(ks-dx,z.real/sd,width=.062,label="Real part",color="#235b87")
    axes[0].bar(ks+dx,z.imag/sd,width=.062,label="Growth rate",color="#c88638")
    axes[0].axhline(0,color="0.3",lw=.7)
    axes[0].set(xlabel="Dimensionless wavenumber",ylabel="Difference / noise s.d.",xticks=ks,title="a    Two separated parameter pairs")
    axes[0].legend(frameon=False,fontsize=8)
    budgets=(1,2,4,6)
    for label,quantity,col,mk in [("Distance ≤ 1","within_one_noise_unit","#235b87","o"),("Distance ≤ 2","within_two_noise_units","#b85a37","s")]:
        axes[1].plot(budgets,[search[str(x)][quantity] for x in budgets],color=col,marker=mk,label=label)
    axes[1].set(xticks=budgets,xlabel="Number of complex frequencies",ylabel="Cases with a separated partner",title="b    Finite search over 124 cases")
    axes[1].set_ylim(bottom=0);axes[1].legend(frameon=False,fontsize=8)
    for ext in ("png","svg","pdf"):fig.savefig(OUT/("spectral_ambiguity."+ext),dpi=300)
    plt.close(fig)
    family=list(csv.DictReader(open(OUT/"profile_mismatch_common_cohort.csv")))
    fig,axes=plt.subplots(1,2,figsize=(7.5,2.9),constrained_layout=True)
    ordered=["tanh","erf","algebraic"]; x=np.arange(3); signs=[-.19,.19]
    for j,(param,col,label) in enumerate([("m","#235b87","Magnetic parameter"),("d","#c88638","Thickness")]):
        r=[next(v for v in family if v["parameter"]==param and v["profile"]==p) for p in ordered]
        axes[0].bar(x+signs[j],[float(a["median_abs_error"])/(.30 if param=="m" else .23) for a in r],width=.34,color=col,label=label)
        axes[1].bar(x+signs[j],[100*float(a["coverage"]) for a in r],width=.34,color=col,label=label)
    for ax in axes: ax.set_xticks(x, ["tanh","Error function","Algebraic"]);ax.set_xlabel("Profile generating the data")
    axes[0].set(ylabel="Median error / parameter range",title="a    Four-mode estimate");axes[0].legend(frameon=False,fontsize=7)
    axes[1].set(ylabel="Marginal coverage (%)",ylim=(0,102),title="b    Nominal 90% credible intervals")
    axes[1].axhline(90,color=".3",ls="--",lw=.75)
    for ext in ("png","svg","pdf"):fig.savefig(OUT/("profile_mismatch."+ext),dpi=300)
    plt.close(fig)
    with (OUT/"ambiguous_spectra.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["k","a_re","a_im","b_re","b_im","sigma","delta_re_scaled","delta_im_scaled"])
        w.writerows(zip(ks,a[2].real,a[2].imag,b[2].real,b[2].imag,sd,z.real/sd,z.imag/sd))
    print("Equal-prior pairwise classification error",ndtr(-strongest['distance']/2))

if __name__=="__main__": main()
