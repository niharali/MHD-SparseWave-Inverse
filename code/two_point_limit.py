"""Gaussian two-state discrimination bound at a separated, six-mode ambiguity."""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from spectral import mode

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    design = json.loads((OUT / 'inverse_summary.json').read_text())
    amb = json.loads((OUT / 'ambiguity_summary.json').read_text())
    example = amb['ambiguity']['6']['example']
    cases = [(example['m'], example['d']), (example['partner_m'], example['partner_d'])]
    k = np.asarray(design['design']['6'])
    sigma = .02*np.asarray(design['scales'])
    records = []
    delta = abs(np.diff(np.asarray(cases),axis=0)).ravel()
    for method,n in [('fv',112),('fv',224),('cheb',96),('cheb',128)]:
        z = np.array([[mode(m,d,w,n=n,method=method) for w in k] for m,d in cases])
        if not np.all(np.isfinite(z)):
            raise ValueError('The selected two-state comparison requires six resolved modes per state.')
        distance = np.linalg.norm((z[0]-z[1])/sigma)
        error = ndtr(-distance/2)
        records.append(dict(method=method,n=n,distance=float(distance),
                            equal_prior_optimal_error=float(error),
                            pair_minimax_lower_bound_abs_m=float(error*delta[0]),
                            pair_minimax_lower_bound_abs_d=float(error*delta[1])))
    (OUT/'two_point_limit.json').write_text(json.dumps(dict(cases=cases,k=k.tolist(),noise=.02,results=records),indent=2))
    print(json.dumps(records,indent=2))


if __name__=='__main__':
    main()
