"""Verify the five frozen checkpoints against independently specified problems."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def switches(root):
    paths = ["orbit_main/bang_endpoint.npz", "verified/case_230/solution.npz",
             "physical_case239/terminal_coast_removed.npz", "verified/case_239/continuation.npz",
             "verified/case_239/solution.npz"]
    verifier = root / "solver/certify_ms.py"
    results = []
    for name,case in zip(paths,(230,230,239,239,239),strict=True):
        path = root/"campaign"/name
        with tempfile.TemporaryDirectory() as work:
            dest = Path(work)/"candidate.npz"
            dest.symlink_to(path.resolve())
            env = dict(os.environ, APOPHIS_CAMPAIGN_DIR=work, OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
            subprocess.run([sys.executable,str(verifier),"candidate.npz","--problem",str(root/"problems"/f"case{case}.json")],env=env,check=True,stdout=subprocess.DEVNULL)
            metrics = json.loads((Path(work)/"candidate_certificate.json").read_text())
            results.append(dict(source=name,sha256=digest(path),checks=metrics))
    return dict(verifier_sha256=digest(verifier),runs=results)


if __name__=="__main__":
    (HERE/"results/switches.json").write_text(json.dumps(switches(HERE/"inputs"),indent=2)+"\n")
