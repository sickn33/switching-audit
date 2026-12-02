"""Read the independent physical specification for a fixed-scale Earth escape."""
import hashlib
import json
import math
from pathlib import Path

PROBLEMS = Path(__file__).resolve().parents[1] / "problems"


def load_problem(candidate, path):
    if path is None:
        index = json.loads((PROBLEMS / "archived_inputs.json").read_text())
        name = index.get(hashlib.sha256(candidate.read_bytes()).hexdigest())
        if name is None:
            raise ValueError("Supply --problem for a candidate outside the five indexed archives.")
        path = PROBLEMS / name
    raw = path.read_bytes()
    problem = json.loads(raw)
    for name in ("target_vinf_km_s", "wet_kg", "dry_kg", "thrust_N", "isp_s",
                 "soi_radius_km", "time_penalty_kg_per_day"):
        value = problem[name]
        if type(value) not in (int,float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid problem field {name}")
    if not (problem["wet_kg"] > problem["dry_kg"] > 0 and problem["thrust_N"] > 0
            and problem["isp_s"] > 0 and problem["soi_radius_km"] > 6578.137):
        raise ValueError("Invalid vehicle or sphere in problem specification")
    if type(problem["count"]) is not int or problem["count"] < 1 or not problem["engine"]:
        raise ValueError("Expected a named engine and a positive engine count")
    return problem, hashlib.sha256(raw).hexdigest()
