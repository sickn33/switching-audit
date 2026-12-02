"""Regenerate the target-matched binary Case 239 endpoint in a fresh directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent

def regenerate(work):
    work.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,APOPHIS_CAMPAIGN_DIR=str(work),OPENBLAS_NUM_THREADS="1",
             OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",APOPHIS_ABORT_SLOW="1")
    def run(script,*args):
        with (work/(script+".log")).open("w") as log:
            subprocess.run([sys.executable,str(HERE/"inputs/solver"/(script+".py")),*map(str,args)],
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    seed=HERE/"inputs/campaign/verified/case_239/continuation.npz"
    run("arc_amplitude_homotopy",seed,"init_only")
    run("resume_arc_amplitude",work/"arc_homotopy_start.npz")
    endpoint=work/"bang_endpoint.npz"
    run("certify_ms",endpoint,"--problem",HERE/"inputs/problems/case239.json")
    result=json.loads((work/"bang_endpoint_certificate.json").read_text())
    with np.load(endpoint) as data:
        assert len(data["dur"])==911 and np.all(np.isin(data["modes"],[0,1]))
    assert result["numerical_PMP_checks_passed"] and result["parameters_match_campaign"]
    print("Regenerated 911 arcs. Maximum sign violation:",result["sign_violation_max"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("new_directory",type=Path)
    regenerate(p.parse_args().new_directory.resolve())
