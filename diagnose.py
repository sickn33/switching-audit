"""Locate sign defects on both sides of each switch and reconstruct the local repair."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"inputs/solver"))
# Several imported campaign modules define their output directory at import time.
from exact_trajectory import ExactTrajectory, switching
from rotating_ms import dynamics

def crosscheck(z,c):
    # Dual map reconstructed by differentiating (p,a,b) with respect to the
    # radial and transverse velocities at fixed r, independently of switching().
    p,a,b,m,lp,la,lb,lm=z
    r=p/(1+a)
    vr=b/np.sqrt(p)
    vt=(1+a)/np.sqrt(p)
    def pairing(v,w):
        return lp*(r*w)**2+la*(r*w*w-1)+lb*r*v*w
    eps=1e-25
    radial=pairing(vr+1j*eps,vt).imag/eps
    transverse=pairing(vr,vt+1j*eps).imag/eps
    return -np.hypot(radial,transverse)/m-lm/c

def locate(source,center=None):
    with np.load(HERE/"inputs/campaign"/source) as archive:
        s=dict(archive)
    tr=ExactTrajectory(s)
    c=float(s["c"]); mode=s["modes"];owner=s["owner"]
    tau=np.linspace(0,1,65)
    ys=tr.sol.sol(tau).reshape(8,tr.n,-1)
    flat=ys.reshape(8,-1)
    original=switching(flat,c)
    independent=crosscheck(flat,c)
    error=float(np.max(np.abs(original-independent)))
    signed=(original.reshape(tr.n,-1)*(2*mode[:,None]-1))
    is_switch=np.zeros_like(signed,dtype=bool)
    is_switch[:-1,-1]=np.diff(mode)!=0
    is_switch[1:,0]=np.diff(mode)!=0
    def best(mask):
        i,j=np.unravel_index(np.where(mask,signed,-np.inf).argmax(),signed.shape)
        return (float(signed[i,j]),int(i),float(tau[j]))
    boundary=best(is_switch)
    interior=best(~is_switch)
    # Use dS/dlongitude to locate extrema even in a first or last sampling cell.
    f=dynamics(flat,tr.A,c,np.repeat(mode,len(tau)),tr.beta)
    deriv=switching(flat+1j*1e-24*f,c).imag.reshape(signed.shape)/1e-24
    for i,j in zip(*np.where(deriv[:,:-1]*deriv[:,1:]<0)):
        def rate(v):
            z=tr.segment(i,v)[:,None]
            rhs=dynamics(z,tr.A,c,mode[i:i+1],tr.beta)
            return float(switching(z+1j*1e-24*rhs,c).imag[0]/1e-24)
        root=brentq(rate,tau[j],tau[j+1],xtol=1e-12)
        value=float(switching(tr.segment(i,root)[:,None],c)[0]*(2*mode[i]-1))
        if value>interior[0]: interior=(value,int(i),float(root))
    peak=max(interior,boundary)
    value,i,t=peak
    angle=float(tr.grid[i]+t*tr.h[i])
    cuts=np.r_[0,np.cumsum(s["dur"])]
    result=dict(source=source,arc_one_based=int(owner[i])+1,segment_one_based=i+1,
                longitude=angle,throttle=float(mode[i]),location="switch boundary" if peak==boundary else "arc interior",
                signed_max=value,interior_positive=max(0.,interior[0]),switch_positive=max(0.,boundary[0]),
                law_max_abs_difference=error,arcs=len(s["dur"]))
    if source.endswith("case_239/continuation.npz"): center=angle
    if center is not None:
        grid=np.linspace(center-1.6,center+1.6,801)
        u=mode[np.clip(np.searchsorted(tr.grid,grid,side="right")-1,0,tr.n-1)]
        result.update(curve=np.column_stack((grid,crosscheck(tr(grid),c),u)).tolist(),
                      switches=cuts[(cuts>grid[0])&(cuts<grid[-1])].tolist())
        if source.endswith("continuation.npz"):
            lo,hi=cuts[owner[i]:owner[i]+2]
            roots=[]
            f=lambda x:float(crosscheck(tr([x]),c)[0])
            sample=np.linspace(lo,hi,max(100,int((hi-lo)*50)))
            vals=crosscheck(tr(sample),c)
            for a in np.flatnonzero(vals[:-1]*vals[1:]<0):
                root=brentq(f,sample[a],sample[a+1])
                if lo+1e-5<root<hi-1e-5: roots.append(root)
            result["interior_roots"]=roots
    return result

def main():
    rows=[];center=None
    for r in json.loads((HERE/"results/switches.json").read_text())["runs"]:
        row=locate(r["source"],center)
        assert abs(row["signed_max"]-r["checks"]["sign_violation_max"])<1e-10
        assert row["law_max_abs_difference"]<1e-10
        if r["source"].endswith("case_239/continuation.npz"):center=row["longitude"]
        rows.append(row)
    assert [r["location"] for r in rows]==["arc interior","switch boundary","arc interior","arc interior","switch boundary"]
    assert rows[-2]["interior_positive"]>1e-4 and rows[-1]["interior_positive"]<1e-12
    (HERE/"results/locations.json").write_text(json.dumps(rows,indent=2)+"\n")

if __name__=="__main__":main()
