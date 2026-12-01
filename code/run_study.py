"""Run every numerical stage and record package versions, elapsed time and outputs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

STAGES = (
    "verify_spectrum", "diagnose_flux", "plot_solver", "build_inverse_data",
    "inverse_benchmark", "ambiguity_analysis", "two_point_limit",
    "identifiability", "local_geometry", "inverse_refinement",
    "profile_uncertainty", "plot_inverse_mechanism", "sensor_traces", "neural_trial",
    "plot_extended_results",
)
DEPS=("numpy","scipy","matplotlib")


def inventory(folder):
    return {p.name:(p.stat().st_mtime_ns,p.stat().st_size) for p in folder.iterdir() if p.is_file()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3,help="number of workers for parallel grid calculations")
    args=parser.parse_args()
    if args.workers<1:parser.error("--workers must be a positive integer")
    code=Path(__file__).resolve().parent
    out=code.parent/"results"; out.mkdir(parents=True,exist_ok=True)
    logs=out/"stage_logs"; logs.mkdir(exist_ok=True)
    env=dict(os.environ,MHD_WORKERS=str(args.workers),OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OMP_NUM_THREADS="1",MPLBACKEND="Agg",PYTHONUTF8="1")
    run={"python":sys.version,"platform":platform.platform(),"machine":platform.machine(),
         "logical_cpus":os.cpu_count(),"grid_workers":args.workers,
         "packages":{p:importlib.metadata.version(p) for p in DEPS},"stages":[]}
    started=time.perf_counter(); owners={}
    for name in STAGES:
        before=inventory(out); begin=time.perf_counter()
        print(f"Running {name} ...",flush=True)
        log=logs/(name+".log")
        with log.open("w",encoding="utf-8") as handle:
            process=subprocess.run([sys.executable,str(code/(name+".py"))],cwd=code.parent,
                                   env=env,stdout=handle,stderr=subprocess.STDOUT)
        if process.returncode:
            raise SystemExit(f"{name} failed (exit {process.returncode}). See {log}")
        after=inventory(out); changed=sorted(p for p in after if before.get(p)!=after[p])
        for filename in changed:
            if filename in owners:
                raise RuntimeError(f"Both {name} and {owners[filename]} wrote {filename}")
            owners[filename]=name
        run["stages"].append({"script":name+".py","seconds":round(time.perf_counter()-begin,3),"outputs":changed})
    run["total_seconds"]=round(time.perf_counter()-started,3)
    run["script_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob("*.py"))}
    (out/"run_manifest.json").write_text(json.dumps(run,indent=2),encoding="utf-8")
    print(f"Finished in {run['total_seconds']} seconds. See {out/'run_manifest.json'}",flush=True)


if __name__=="__main__":main()
