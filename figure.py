"""Generate manuscript figures from the saved experimental outputs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/"results"/name).read_text())
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"pdf.fonttype":42})
blue,orange,green="#245285","#ab4924","#276b5c"
runs=read("switches.json")["runs"]
fig,ax=plt.subplots(figsize=(6.1,2.5),layout="constrained")
for r,lab in zip(runs,["Base candidate","230 accepted","239 intermediate","239 at target","239 accepted"]):
    m=r["checks"];xx=m["boundary_continuity_max"];yy=m["sign_violation_max"]
    ax.scatter(xx,yy,s=27,color=green if m["numerical_PMP_checks_passed"] else orange)
    dy=9 if lab=="239 at target" else -9 if lab=="239 intermediate" else 7
    left=lab=="230 accepted"
    ax.annotate(lab,(xx,yy),xytext=(-5 if left else 5,dy),ha="right" if left else "left",
                textcoords="offset points",fontsize=8)
ax.axhline(1e-6,color=orange,lw=1,ls="--");ax.axvline(1e-8,color=blue,lw=1,ls=":")
ax.set(xscale="log",yscale="log",xlim=(8e-13,2e-8),ylim=(2e-15,4),xlabel="Maximum boundary or continuity residual",ylabel="Maximum switch-sign violation")
fig.savefig(HERE/"residuals.pdf");plt.close(fig)

rows=read("locations.json")[-2:]
fig,(ax,cmd)=plt.subplots(2,1,sharex=True,figsize=(6.25,2.9),layout="constrained",
                         gridspec_kw={"height_ratios":[2,1]})
for row,label,col,style in zip(rows,["At target, before repair","After repair"],[orange,blue],["-","--"]):
    x,y,u=np.asarray(row["curve"]).T
    ax.plot(x,y*1e4,label=label,color=col,ls=style,lw=1.5)
    switches=row["switches"]
    edges=[x[0],*switches,x[-1]]
    cmd.stairs(([1,0,1] if switches else [1]),edges,color=col,ls=style,baseline=None)
ax.axhline(0,color="0.5",lw=.7);ax.set(ylabel=r"$S\,/\,10^{-4}$",ylim=(-3,1.5))
ax.legend(ncol=2,loc="lower center",frameon=False,fontsize=8)
cmd.set(xlabel="Unwrapped longitude from launch (rad)",ylabel="Throttle",yticks=[0,1],ylim=(-.15,1.15),xlim=(144.25,144.42))
fig.savefig(HERE/"repair.pdf")
