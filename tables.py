"""Generate manuscript table bodies from the numerical result files."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/"results"/name).read_text())
def table(number,rows):
    target=ROOT/"tables";target.mkdir(exist_ok=True)
    (target/f"table{number}.tex").write_text("\n".join(" & ".join(map(str,row))+r"\\" for row in rows)+r"\bottomrule"+"\n")
def sci(x,d):
    m,e=f"{x:.{d}e}".split("e")
    return "$"+m+r"\,10^{"+str(int(e))+"}$"
labels=["Base-family negative control","230, accepted endpoint","239, final coast removed","239, continuation at target","239, repaired endpoint"]
rows=[]
for label,rec,location in zip(labels,read("switches.json")["runs"],read("locations.json"),strict=True):
    m=rec["checks"]
    rows.append([label,sci(m["boundary_continuity_max"],2),sci(m["sign_violation_max"],3),location["location"],"Pass" if m["numerical_PMP_checks_passed"] else "Reject"])
table(1,rows)
