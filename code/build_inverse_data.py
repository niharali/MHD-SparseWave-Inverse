"""Generate cross-checked model and independent test frequencies for sparse inversion."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import csv
import itertools
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from spectral import mode

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
K = np.linspace(.6, 1.6, 6)
M = np.linspace(.05, .35, 21)
D = np.linspace(.15, .38, 21)
TEST_SEED = 291041


def solve_case(args):
    case, m, d, structure, role = args
    result = []
    nc, nf = (56, 80) if role == "grid" else (80, 112)
    for k in K:
        cheb = mode(m, d, k, profile=structure, n=nc, method="cheb")
        flux = mode(m, d, k, profile=structure, n=nf, method="fv")
        mismatch = abs(cheb - flux)/abs(flux) if np.isfinite(cheb) and np.isfinite(flux) else np.nan
        status = "matched" if np.isfinite(mismatch) and mismatch <= .01 else "unresolved"
        omega = (cheb if role == "grid" else flux) if status == "matched" else np.nan+1j*np.nan
        result.append((case, m, d, structure, float(k), omega.real, omega.imag, status,
                       mismatch, cheb.real, cheb.imag, flux.real, flux.imag))
    return result


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(("case_id", "m", "d", "profile", "k", "true_re", "true_im", "status",
                         "solver_mismatch", "cheb_re", "cheb_im", "fv_re", "fv_im"))
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    points = qmc.scale(qmc.LatinHypercube(2, seed=TEST_SEED).random(128), [M[0],D[0]], [M[-1],D[-1]])
    grid_jobs = [(i, m, d, "tanh", "grid") for i,(m,d) in enumerate(itertools.product(M,D))]
    test_jobs = [(i, m, d, "tanh", "test") for i,(m,d) in enumerate(points)]
    for form in ("erf","algebraic"):
        test_jobs += [(i,m,d,form,"test") for i,(m,d) in enumerate(points[:32])]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("MHD_WORKERS", "3"))) as pool:
        grid = list(pool.map(solve_case, grid_jobs, chunksize=3))
        omega = np.array([[complex(row[5],row[6]) for row in block] for block in grid]).reshape(len(M),len(D),len(K))
        np.savez_compressed(OUT/"model_grid.npz", mg=M, dg=D, ks=K, omega=omega)
        save_rows(OUT/"lookup_modes.csv", itertools.chain.from_iterable(grid))
        test = list(pool.map(solve_case, test_jobs, chunksize=2))
        save_rows(OUT/"inverse_cases.csv", itertools.chain.from_iterable(test))
    print(f"Grid and test tables completed in {time.perf_counter()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
