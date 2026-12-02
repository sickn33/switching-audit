"""Regression cases for independent target and hardware binding on an accepted flight."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
verifier=HERE/"inputs/solver/certify_ms.py"
source=HERE/"inputs/campaign/verified/case_239/solution.npz"
problems=HERE/"inputs/problems"


def verify(path,problem,directory,check=True):
    env=dict(os.environ,APOPHIS_CAMPAIGN_DIR=str(directory),OPENBLAS_NUM_THREADS="1")
    args=[sys.executable,str(verifier),str(path)]
    if problem is not None: args+=["--problem",str(problem)]
    proc=subprocess.run(args,capture_output=True,text=True,env=env,check=check)
    if not check:return proc
    return json.loads((directory/(path.stem+"_certificate.json")).read_text())


def test_independent_specification():
    gate="numerical_PMP_checks_passed"
    with tempfile.TemporaryDirectory() as work:
        d=Path(work)
        assert verify(source,None,d)[gate]  # hash-indexed historical input
        wrong=verify(source,problems/"case230.json",d)
        assert not wrong[gate] and not wrong["declared_vinf_matches"] and wrong["achieved_c3_error_km2_s2"]>3
        spec=json.loads((problems/"case239.json").read_text())
        spec["thrust_N"]*=1.1
        path=d/"different-thrust.json";path.write_text(json.dumps(spec))
        wrong=verify(source,path,d)
        assert not wrong[gate] and not wrong["parameters_match_campaign"]
        with np.load(source) as s:
            raw={k:s[k] for k in s.files if k not in ("target_vinf","Etarget")}
        stripped=d/"without_metadata.npz";np.savez(stripped,**raw)
        wrong=verify(stripped,problems/"case230.json",d)
        assert not wrong[gate] and wrong["achieved_c3_error_km2_s2"]>3
        proc=verify(stripped,None,d,False)
        assert proc.returncode!=0 and "--problem" in proc.stderr


if __name__=="__main__":
    test_independent_specification()
    print("External target, physical parameters, missing metadata and legacy lookup passed.")
