"""Finite-grid local conditioning and separated-pair search in synthetic test cases."""
from pathlib import Path
import itertools
import json

import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from inverse_benchmark import design_order, dump_csv, load_cases

OUT = Path(__file__).resolve().parents[1] / "results"
NOISE = 0.02
MIN_SEPARATION = 0.5

def local_diagnostics(model, design, sigma):
    """Jacobian of real/imag components w.r.t. parameters scaled by prior spans."""
    m_grid, d_grid, frequencies = model["mg"], model["dg"], model["omega"]
    m_span, d_span = np.ptp(m_grid), np.ptp(d_grid)
    records = []
    for i in range(1, len(m_grid) - 1):
        for j in range(1, len(d_grid) - 1):
            points = [frequencies[a,b] for a,b in ((i,j),(i-1,j),(i+1,j),(i,j-1),(i,j+1))]
            if not np.isfinite(points).all():
                continue
            dz_dm = (points[2] - points[1]) * m_span / (m_grid[i+1] - m_grid[i-1])
            dz_dd = (points[4] - points[3]) * d_span / (d_grid[j+1] - d_grid[j-1])
            complex_jac = np.column_stack((dz_dm, dz_dd)) / sigma[:,None]
            for b, indices in sorted(design.items()):
                selected = complex_jac[list(indices)]
                jacobian = np.vstack((selected.real, selected.imag))
                _, values, right = np.linalg.svd(jacobian, full_matrices=False)
                weak = right[-1]
                if weak[0] < 0:
                    weak = -weak
                records.append(dict(i=i, j=j, m=m_grid[i], d=d_grid[j], budget=b,
                                    sigma_max=values[0],sigma_min=values[-1],
                                    condition=values[0]/values[-1],
                                    weak_unit_m=weak[0],weak_unit_d=weak[1],
                                    weak_angle_degrees=np.rad2deg(np.arctan2(weak[1],weak[0]))))
    return records

def separated_pairs(model, design, sigma):
    """Different test truths at least one-half of a prior span apart in Euclidean distance."""
    spans = np.array([np.ptp(model["mg"]),np.ptp(model["dg"])])
    complete = [(cid, np.array([m,d]), z) for (profile,cid),(m,d,z) in load_cases().items()
                if profile == "tanh" and np.isfinite(z).all()]
    records = []
    for (cid_a,a,za),(cid_b,b,zb) in itertools.combinations(complete,2):
        separation = float(np.linalg.norm((a-b)/spans))
        if separation < MIN_SEPARATION:
            continue
        discrepancies = np.abs((za-zb)/sigma)
        row = dict(case_a=cid_a, case_b=cid_b, m_a=a[0],d_a=a[1],m_b=b[0],d_b=b[1],
                   parameter_distance=separation)
        for bgt,ix in sorted(design.items()):
            row[f"distance_{bgt}"] = float(np.linalg.norm(discrepancies[list(ix)]))
        records.append(row)
    # Choose the smallest one-channel discrepancy. Additional channels are not used in selection.
    example = min(records, key=lambda r: r["distance_1"])
    cases = {cid:z for cid,p,z in complete}
    per_mode = []
    for k,a,b,s in zip(model["ks"],cases[example["case_a"]],cases[example["case_b"]],sigma):
        per_mode.append(dict(k=k, omega_re_a=a.real, omega_im_a=a.imag,
                             omega_re_b=b.real, omega_im_b=b.imag, component_noise_sd=s,
                             delta_re_sd=(a-b).real/s,delta_im_sd=(a-b).imag/s,
                             norm_sd=abs(a-b)/s))
    return records, example, per_mode, len(complete)

def plot(model, rows, modes, chosen):
    plt.rcParams.update({"font.size":8.1, "axes.spines.top":False, "axes.spines.right":False,
                         "pdf.fonttype":42, "svg.fonttype":"none"})
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.05),layout="constrained",gridspec_kw={"width_ratios":[1.06,1]})
    ax=axes[0]
    six=[r for r in rows if r["budget"]==6]
    m_grid,d_grid=model["mg"],model["dg"]
    blank=np.full((len(d_grid),len(m_grid)),np.nan)
    for r in six: blank[r["j"],r["i"]]=np.log10(r["condition"])
    cmap=plt.get_cmap("viridis").copy()
    cmap.set_bad("#ebebeb")
    mesh=ax.pcolormesh(m_grid,d_grid,blank,cmap=cmap,shading="nearest",rasterized=True)
    segments=[]
    for r in six:
        if r["i"]%3!=1 or r["j"]%3!=1: continue
        p=np.array([r["m"],r["d"]])
        half=.052*np.array([r["weak_unit_m"]*np.ptp(m_grid),r["weak_unit_d"]*np.ptp(d_grid)])
        segments.append([p-half,p+half])
    ax.add_collection(LineCollection(segments,color="white",linewidths=1.3))
    ax.set(xlabel=r"Magnetic parameter $m$",ylabel=r"Thickness $d$",xlim=(m_grid[0],m_grid[-1]),
           ylim=(d_grid[0],d_grid[-1]),title="a   Local sensitivity, six modes")
    fig.colorbar(mesh,ax=ax,pad=.02,label=r"$\log_{10}\,\kappa$")
    ax=axes[1]
    ks=np.array([r["k"] for r in modes])
    ax.bar(ks-.035,[r["delta_re_sd"] for r in modes],width=.065,color="#356d99",label="Real part")
    ax.bar(ks+.035,[r["delta_im_sd"] for r in modes],width=.065,color="#c96a36",label="Imaginary part")
    ax.axhline(0,color="#333333",lw=.7)
    ax.set(xticks=ks, xlabel=r"Wavenumber $k$",ylabel="Difference / component noise s.d.",
           title=f"b   Test cases {chosen['case_a']} and {chosen['case_b']}")
    ax.legend(frameon=False,fontsize=7)
    for ext in ("png","svg","pdf"): fig.savefig(OUT/f"identifiability.{ext}",dpi=320)
    plt.close(fig)

def main():
    with np.load(OUT/"model_grid.npz") as model:
        scales=np.maximum(.05,np.nanmedian(np.abs(model["omega"]),axis=(0,1)))
        design,_=design_order(model,scales)
        sigma=NOISE*scales
        local=local_diagnostics(model, design, sigma)
        pairs,example,modes,complete=separated_pairs(model,design,sigma)
        dump_csv(OUT/"identifiability_local.csv",local)
        dump_csv(OUT/"identifiability_pair_search.csv",pairs)
        dump_csv(OUT/"identifiability_selected_pair.csv",[example])
        dump_csv(OUT/"separated_pair_modes.csv",modes)
        plot(model,local,modes,example)
        groups={}
        for b in sorted(design):
            r=[p for p in local if p["budget"]==b]
            groups[b]=dict(wavenumbers=list(model["ks"][list(design[b])]),interior_complete_nodes=len(r),
                           median_condition=np.median([p["condition"] for p in r]),max_condition=max(p["condition"] for p in r),
                           min_condition=min(p["condition"] for p in r),median_sigma_min=np.median([p["sigma_min"] for p in r]),
                           median_weak_angle_degrees=np.median([p["weak_angle_degrees"] for p in r]),
                           opposite_sign_fraction=np.mean([p["weak_unit_d"]<0 for p in r]))
        out=dict(noise_fraction=NOISE, min_scaled_parameter_distance=MIN_SEPARATION,
                 unit_spans=[np.ptp(model["mg"]),np.ptp(model["dg"])],component_noise_sd=sigma.tolist(),
                 complete_test_cases=complete, candidate_pairs=len(pairs),interior_candidate_nodes=(len(model["mg"])-2)*(len(model["dg"])-2),
                 pairs_distance_below_one={str(b):sum(r[f"distance_{b}"]<1 for r in pairs) for b in design},
                 local=groups,example=example,expected_binary_error={str(b):float(ndtr(-example[f"distance_{b}"]/2)) for b in design})
        (OUT/"identifiability.json").write_text(json.dumps(out, indent=2)+"\n")
        print(json.dumps(out,indent=2))

if __name__=="__main__":
    main()
