"""Recover complex modal frequencies from two synthetic, spatially separated sensors.

Run after inverse_study grid generation for parameter estimates; frequency fits
can also be run independently. Array-valued source data and summaries are saved.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

from spectral import mode

OUT = Path(__file__).resolve().parents[1] / "results"
WAVENUMBERS = np.arange(3, 9) / 5
TIME = np.linspace(0, 6, 61)
STATIONS = np.array([0., 1.1])
CASES = [(m, d) for m in (.08, .16, .24, .32) for d in (.19, .29)]
N_REPEAT = 12
SEED = 907314


def fit_frequency(signal, t, k, sd):
    # Two measured real signals determine the Fourier quadrature at a known k.
    angle = k * STATIONS[1]
    quadrature = (np.cos(angle) * signal[0] - signal[1]) / np.sin(angle)
    analytic = signal[0] + 1j * quadrature
    lag = 8
    g0 = np.vdot(analytic[:-lag], analytic[lag:]) / np.vdot(analytic[:-lag], analytic[:-lag])
    generator = np.log(g0) / (t[lag] - t[0])
    design_phase = k * STATIONS[:, None]
    def design(r):
        z = np.exp((r[1] - 1j * r[0]) * (t[None, :] - t[0]) + 1j * design_phase)
        return np.column_stack((z.real.ravel(), -z.imag.ravel()))
    flat = signal.ravel()
    def residual(r):
        X = design(r)
        return X @ np.linalg.lstsq(X, flat, rcond=None)[0] - flat
    result = least_squares(residual, [-generator.imag, generator.real], xtol=1e-11, ftol=1e-11)
    if not result.success:
        raise RuntimeError(result.message)
    X = design(result.x)
    amp = np.linalg.lstsq(X, flat, rcond=None)[0]
    tau = np.broadcast_to(t - t[0], signal.shape).ravel()
    field = (X[:, 0] - 1j * X[:, 1]) * complex(*amp)
    # Frequency and growth derivatives are time times the quadrature and real field.
    J = np.column_stack((X, tau * field.imag, tau * field.real))
    cov = (sd ** 2 * np.linalg.inv(J.T @ J))[-2:, -2:]
    return complex(*result.x), cov, (X @ amp).reshape(signal.shape)


def csv_write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace_experiment():
    rng = np.random.default_rng(SEED)
    log, fits, trace_rows = [], [], []
    for m, d in CASES:
        pair = []
        for k in WAVENUMBERS:
            fv = mode(m, d, k, n=112, method="fv")
            cc = mode(m, d, k, n=80, method="cheb")
            if not np.isfinite(fv + cc) or abs(fv - cc) > .01 * abs(fv):
                raise ValueError(f"Uncorroborated truth at m={m}, d={d}, k={k}")
            pair.append(fv)
        for rep in range(N_REPEAT):
            for j, (k, freq) in enumerate(zip(WAVENUMBERS, pair)):
                # Normalize maximum possible growing-mode amplitude at end of window to 1e-4.
                a0 = 1e-4 * np.exp(-freq.imag * TIME[-1])
                aphase, bphase = rng.uniform(0, 2*np.pi, 2)
                phase = k * STATIONS[:, None] - freq.real * TIME
                growing = a0 * np.exp(freq.imag*TIME) * np.cos(phase + aphase)
                decaying = a0 * np.exp(-freq.imag*TIME) * np.cos(phase + bphase)
                sd = .02 * np.sqrt(np.mean(growing**2))
                error = rng.normal(0., sd, growing.shape)
                for ratio in (0., .5):
                    measured = growing + ratio * decaying + error
                    # The truncated fit uses the same record as the full fit.
                    for start in (0., 2.):
                        mask = TIME >= start
                        est, cov, predicted = fit_frequency(measured[:, mask], TIME[mask], k, sd)
                        fits.append((m,d,rep,j,ratio,start,freq,est,cov))
                        log.append(dict(m=m,d=d,rep=rep,k=k,decaying_to_growing_at_zero=ratio,
                                        start_time=start,true_re=freq.real,true_im=freq.imag,fit_re=est.real,
                                        fit_im=est.imag,noise_sd=sd,var_re=cov[0,0],cov_re_im=cov[0,1],
                                        var_im=cov[1,1],abs_complex_error=abs(est-freq)))
                        if (m,d,rep,j)==(.16,.29,0,2) and start==0.:
                            for ix,x in enumerate(STATIONS):
                                for ti,t in enumerate(TIME):
                                    trace_rows.append(dict(x=x,t=t,ratio=ratio,signal=measured[ix,ti],
                                                           clean_growing=growing[ix,ti],fitted=predicted[ix,ti]))
    csv_write("trace_frequency_fits.csv", log)
    csv_write("trace_example.csv", trace_rows)
    plot_examples(log, trace_rows)
    return log


def plot_examples(rows, ex):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.1), constrained_layout=True)
    for x,color in zip(STATIONS, ("#137278","#b3522a")):
        r = [s for s in ex if s["x"]==x and s["ratio"]==.5]
        axs[0].plot([s["t"] for s in r], [s["fitted"]*1e5 for s in r], color=color)
        axs[0].scatter([s["t"] for s in r[::2]], [s["signal"]*1e5 for s in r[::2]],
                       s=8, color=color, alpha=.6, label=f"x={x:g}")
    axs[0].set(xlabel="Time", ylabel="Signal (×10⁻⁵)", title="a   Two-station record")
    axs[0].legend(frameon=False)
    for ratio,color,lab in [(0., "#137278","Growing mode"),(.5,"#b3522a","Growing + decaying")]:
        for start,ls in [(0.,"-"),(2.,"--")]:
            er=np.sort([q["abs_complex_error"] for q in rows if q["decaying_to_growing_at_zero"]==ratio and q["start_time"]==start])
            axs[1].semilogx(er,np.arange(1,len(er)+1)/len(er),color=color,ls=ls,
                            label=f"{lab}, t≥{start:g}")
    axs[1].set(xlabel="Absolute complex frequency error",ylabel="Cumulative fraction",title="b   Frequency extraction")
    axs[1].legend(frameon=False,fontsize=7)
    for ax in axs:
        ax.spines[['top','right']].set_visible(False)
    for ext in ('png','svg'):
        fig.savefig(OUT/f"trace_extraction.{ext}",dpi=220)
    plt.close(fig)


def recovery(rows, grid):
    data=np.load(grid)
    mg,dg,ks,omega=[data[key] for key in ('mg','dg','ks','omega')]
    np.testing.assert_allclose(ks,WAVENUMBERS)
    ma=np.linspace(mg[0],mg[-1],81)
    da=np.linspace(dg[0],dg[-1],81)
    evals=np.array(np.meshgrid(ma,da,indexing="ij")).reshape(2,-1).T
    response=RegularGridInterpolator((mg,dg),omega)(evals)
    valid=np.all(np.isfinite(response),axis=1)
    response,evals=response[valid],evals[valid]
    estimates=[]
    for m,d in CASES:
        for rep in range(N_REPEAT):
            for ratio in (0.,.5):
                for start in (0.,2.):
                    sel=[q for q in rows if (float(q["m"]),float(q["d"]),int(q["rep"]),float(q["decaying_to_growing_at_zero"]),float(q["start_time"]))==(m,d,rep,ratio,start)]
                    sel.sort(key=lambda q:float(q["k"]))
                    obs=np.array([complex(float(q["fit_re"]),float(q["fit_im"])) for q in sel])
                    prec=np.array([np.linalg.inv([[float(s['var_re']),float(s['cov_re_im'])],
                                                  [float(s['cov_re_im']),float(s['var_im'])]]) for s in sel])
                    dz=response-obs
                    delta=np.stack((dz.real,dz.imag),axis=-1)
                    ls=np.einsum("pki,kij,pkj->p",delta,prec,delta)
                    mh,dh=evals[np.argmin(ls)]
                    estimates.append(dict(m=m,d=d,rep=rep,ratio=ratio,start=start,
                                          m_hat=mh,d_hat=dh,m_abs=float(abs(mh-m)),
                                          d_abs=float(abs(dh-d)),b_abs=float(abs(np.sqrt(mh)-np.sqrt(m)))))
    csv_write('trace_parameter_fits.csv',estimates)
    return estimates


def summary(rows,estimates):
    out={'seed':SEED,'cases':CASES,'ks':WAVENUMBERS.tolist(),'n_repeats':N_REPEAT,'sample_times':[0.,6.,.1],'stations':STATIONS.tolist(),'per_sensor_noise_sd_fraction_of_pooled_clean_rms':.02,'conditions':[]}
    for ratio in [0.,.5]:
        for start in [0.,2.]:
            group=[s for s in rows if float(s['decaying_to_growing_at_zero'])==ratio and float(s['start_time'])==start]
            er=np.array([float(s['abs_complex_error']) for s in group])
            gr=np.array([float(s['fit_im'])-float(s['true_im']) for s in group])
            prop={'initial_decaying_ratio':ratio,'start':start,'number_of_fits':len(er),'median_complex_error':np.median(er),'p90_complex_error':np.quantile(er,.9),'median_abs_growth_error':np.median(abs(gr))}
            est=[s for s in estimates if s['start']==start and s['ratio']==ratio]
            if est:
                for name in ('m_abs','d_abs','b_abs'):
                    prop['median_'+name]=np.median([s[name] for s in est])
                prop['inverse_replicates']=len(est)
            out['conditions'].append(prop)
    (OUT/'trace_summary.json').write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits-only',action='store_true',help="Generate frequency fits without the subsequent parameter inversion")
    parser.add_argument('--reuse-fits',action='store_true',help="Read existing trace frequency fits for inversion")
    parser.add_argument('--grid',type=Path,default=OUT/'model_grid.npz')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.reuse_fits:
        with (OUT/'trace_frequency_fits.csv').open() as f:
            rows=list(csv.DictReader(f))
    else:
        rows=trace_experiment()
    estimates=[] if args.fits_only else recovery(rows,args.grid)
    summary(rows,estimates)
