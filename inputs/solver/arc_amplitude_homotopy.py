"""Continue an exact bang-arc extremal to a Hamiltonian-minimizing arc set.
At h=0, inserted boundaries are exact S=0 roots in the existing trajectory.
The throttle of each violating subarc is then continued to the opposite bang.
"""
from exact_trajectory import *
from pathlib import Path
s=np.load(OUT/sys.argv[1]);seed_h=float(s.get('homotopy',0)) if 'preserve_h' in sys.argv else 0.;assert seed_h<1;A=float(s['A']);c=float(s['c']);R=float(s['R']);beta=float(s['beta']);Etarget=float(s.get('Etarget',0));metadata={k:s[k] for k in ['Etarget','m0','dry','engine','N','target_vinf'] if k in s};tr=ExactTrajectory(s)
# Verify the custom dense evaluation against SciPy's dense output.
err=0.;coordinate_roundoff=0.
for i,t in zip(np.linspace(0,tr.n-1,7,dtype=int),np.linspace(.13,.89,7)):
 theta=tr.grid[i]+t*tr.h[i]
 # Both implementations must be compared at the same representable point.
 # Recovering local time from a large longitude loses a few ulps; comparing
 # against the originally requested t instead can falsely reject identical
 # interpolants near the last segment.
 actual=(theta-tr.grid[i])/tr.h[i];coordinate_roundoff=max(coordinate_roundoff,abs(actual-t))
 err=max(err,float(max(abs(tr(theta)[:,0]-tr.sol.sol(actual).reshape(8,tr.n)[:,i]))))
assert err<1e-11;print('DENSE_VERIFICATION',err,'COORDINATE_ROUNDOFF',coordinate_roundoff,flush=True)
oldcuts=np.r_[0,np.cumsum(s['dur'])];oldmodes=np.array([s['modes'][np.where(s['owner']==i)[0][0]] for i in range(len(s['dur']))]);phases=[]
for left,right,u in zip(oldcuts[:-1],oldcuts[1:],oldmodes):
 grid=np.linspace(left,right,max(3,int(np.ceil((right-left)/.025))+1));ss=switching(tr(grid),c);roots=[]
 for i in np.where(ss[:-1]*ss[1:]<0)[0]:
  root=brentq(lambda t:float(switching(tr(t),c)[0]),grid[i],grid[i+1],xtol=1e-11)
  if left+1e-5<root<right-1e-5:roots.append(root)
 cuts=np.r_[left,roots,right]
 for a,b in zip(cuts[:-1],cuts[1:]):phases.append((a,b,float(u),float(switching(tr((a+b)/2),c)[0]<0)))
dur=np.array([b-a for a,b,_,_ in phases]);uold=np.array([u for _,_,u,_ in phases]);unew=np.array([u for _,_,_,u in phases]);initial_modes=uold.copy();uold=(uold-seed_h*unew)/(1-seed_h);starts=[];owner=[];frac=[]
for i,(a,b,_,_) in enumerate(phases):
 coarse=np.linspace(a,b,max(1,int(np.ceil((b-a)/.5)))+1);yy=tr(coarse);mid=tr((coarse[:-1]+coarse[1:])/2);rr=yy[0]/(1+yy[1]);rmax=np.maximum(np.maximum(rr[:-1],rr[1:]),mid[0]/(1+mid[1]));spacing=np.where(rmax<5,.5,np.where(rmax<20,.25,.1))
 local=np.r_[np.concatenate([np.linspace(left,right,max(1,int(np.ceil((right-left)/ds)))+1)[:-1] for left,right,ds in zip(coarse[:-1],coarse[1:],spacing)]),b]
 starts.extend(local[:-1]);owner.extend([i]*(len(local)-1));frac.extend(np.diff(local)/(b-a))
Y=tr(starts);owner=np.array(owner);frac=np.array(frac);base=dict(owner=owner,frac=frac,A=A,c=c,R=R,beta=beta,uold=uold,unew=unew,**metadata)
print('STRUCTURE',len(s['dur']),'to',len(dur),'arcs',len(owner),'nodes','changed',sum(uold!=unew),flush=True)
# The inserted-root problem must reproduce the previous exact trajectory at h=0.
ends,_=propagate(Y,dur[owner]*frac,initial_modes[owner],A,c,beta,rtol=2e-12);r=residual(Y,ends,A,c,R,beta,np.where(np.diff(owner)!=0)[0],Etarget,initial_modes[-1]);print('START_RESIDUAL',max(abs(r)),flush=True)
if max(abs(r))>=1e-7:
 # A coarser local mesh needs a corrected zero-amplitude seed. Keep the
 # original acceptance bound and explicitly solve its shooting equations.
 Y,dur,ok=solve_ms(Y,dur,initial_modes[owner],A,c,R,beta,owner,frac,maxiter=12,tol=1e-10,Etarget=Etarget)
 assert ok,'Remeshed zero-amplitude seed did not converge.'
 ends,_=propagate(Y,dur[owner]*frac,initial_modes[owner],A,c,beta,rtol=2e-12)
 r=residual(Y,ends,A,c,R,beta,np.where(np.diff(owner)!=0)[0],Etarget,initial_modes[-1])
 print('CORRECTED_START_RESIDUAL',max(abs(r)),flush=True)
assert max(abs(r))<1e-7
h=seed_h;step=.00001
np.savez(OUT/'arc_homotopy_start.npz',Y=Y,dur=dur,modes=initial_modes[owner],homotopy=h,success=True,nextstep=.001,**base)
if len(sys.argv)>2 and sys.argv[2]=='init_only':sys.exit(0)
while h<1-1e-12:
 target=min(1.,h+step);modes=((1-target)*uold+target*unew)[owner];print('AMPLITUDE',target,'step',step,flush=True)
 yy,dd,ok=solve_ms(Y.copy(),dur.copy(),modes,A,c,R,beta,owner,frac,maxiter=6,Etarget=Etarget)
 if ok:
  Y=yy;dur=dd;h=target;np.savez(OUT/'arc_homotopy_latest.npz',Y=Y,dur=dur,modes=modes,homotopy=h,success=True,**base);step=min(.1,step*1.5)
 else:
  step*=.5
  if step<1e-6:print('FAILED',h,flush=True);break
print('HOMOTOPY_RESULT',h,flush=True)
