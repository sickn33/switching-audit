import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.special import expit
import json,sys,time
from pathlib import Path
import os
OUT=Path(os.environ.get('APOPHIS_CAMPAIGN_DIR',str(Path(__file__).resolve().parents[1]/'campaign')))
# y = r,vr,vt,m,pr,pvr,pvt,pm; mu=1, reduced ptheta=0

def fun(y,A,c,delta):
 r,v,w,m,pr,a,b,pm=y
 q=np.hypot(a,b); q=np.maximum(q,1e-30)
 S=-q/m-pm/c
 u=expit(-S/delta) if delta else (S<0).astype(float)
 ar=-A*u*a/(m*q);at=-A*u*b/(m*q)
 return np.array([v,w*w/r-1/r**2+ar,-v*w/r+at,-A/c*u,
 a*(w*w/r**2-2/r**3)-b*v*w/r**2,-pr+b*w/r,-2*a*w/r+b*v/r,-A*u*q/m**2])
def ham(y,A,c,delta):
 r,v,w,m,pr,a,b,pm=y; q=np.hypot(a,b);S=-q/m-pm/c
 # stable minimum entropy Hamiltonian
 return pr*v+a*(w*w/r-1/r**2)-b*v*w/r-A*delta*np.logaddexp(0,-S/delta)+A*delta*np.log(2) if delta else pr*v+a*(w*w/r-1/r**2)-b*v*w/r+A*np.minimum(S,0)
def bc(ya,yb,p,A,c,delta,R,energy,beta):
 r,v,w,m,pr,a,b,pm=yb
 return np.r_[ya[:4]-[1,0,1,1],r/R-1,(v*v+w*w-2/r-energy)/(2/R+energy),(a*w-b*v)/(np.hypot(v,w)/c),pm+1,(ham(yb,A,c,delta)+beta)/(A/c)]
def guide(A,c,R,energy):
 def rhs(t,y,u):
  r,v,w,m=y; speed=np.hypot(v,w)
  return [v,w*w/r-1/r**2+A*u*v/(m*speed),-v*w/r+A*u*w/(m*speed),-A*u/c]
 def en(t,y):return y[1]**2+y[2]**2-2/y[0]-energy
 en.terminal=True;en.direction=1
 burn=solve_ivp(lambda t,y:rhs(t,y,1),(0,2*c/A),[1,0,1,1],events=en,rtol=1e-9,atol=1e-11,dense_output=True,max_step=min(1,0.1/A))
 if not len(burn.t_events[0]):raise RuntimeError('guide energy failed')
 tb=burn.t[-1]
 def rad(t,y):return y[0]-R
 rad.terminal=True;rad.direction=1
 coast=solve_ivp(lambda t,y:rhs(t,y,0),(tb,tb+10000),burn.y[:,-1],events=rad,rtol=1e-9,atol=1e-11,dense_output=True)
 if not len(coast.t_events[0]):raise RuntimeError('guide radius failed')
 tf=coast.t[-1]; tt=np.unique(np.r_[np.linspace(0,tb,max(100,int(tb/2))),np.linspace(tb,tf,100)])
 yy=np.column_stack([burn.sol(t) if t<=tb else coast.sol(t) for t in tt]);r,v,w,m=yy
 q=m/c; a=-q*v/np.hypot(v,w);b=-q*w/np.hypot(v,w);pr=b*w/r
 guess=np.vstack([yy,pr,a,b,-np.ones_like(tt)])
 return tt/tf,guess,tf

def solve(A,c,R,energy,beta,delta,seed=None,tol=1e-5,max_nodes=60000):
 if seed is None:x,y,tf=guide(A,c,R,energy)
 else:x,y,tf=seed.x,seed.y,seed.p[0]
 return solve_bvp(lambda x,y,p:p[0]*fun(y,A,c,delta),lambda a,b,p:bc(a,b,p,A,c,delta,R,energy,beta),x,y,p=[tf],tol=tol,bc_tol=1e-8,max_nodes=max_nodes,verbose=1,fun_jac=lambda x,y,p:(p[0]*jac(y,A,c,delta),fun(y,A,c,delta)[:,None,:]))
if __name__=='__main__':
 c=3.77941428702; R=924646.793434/6578.137;beta=15/(30.44*86400)*845.05598955/3740
 A=float(sys.argv[1]) if len(sys.argv)>1 else .01; delta=float(sys.argv[2]) if len(sys.argv)>2 else .03
 s=solve(A,c,R,0,beta,delta)
 print('RESULT',s.status,s.message,'tf',s.p,'nodes',len(s.x),'min mass',min(s.y[3]),'bc',np.max(abs(bc(s.y[:,0],s.y[:,-1],s.p,A,c,delta,R,0,beta))),flush=True)
 np.savez(OUT/'bvp_trial.npz',x=s.x,y=s.y,p=s.p,status=s.status,A=A,delta=delta,c=c,R=R,beta=beta)

def jac(y,A,c,delta):
 r,v,w,m,pr,a,b,pm=y;n=y.shape[1];q=np.maximum(np.hypot(a,b),1e-30);dr=-a/q;dt=-b/q
 S=-q/m-pm/c;u=expit(-S/delta)
 gs=np.zeros((8,n));gs[3]=q/m**2;gs[5]=-a/(q*m);gs[6]=-b/(q*m);gs[7]=-1/c
 gu=-u*(1-u)/delta*gs
 J=np.zeros((8,8,n));J[0,1]=1;J[1,0]=-w*w/r**2+2/r**3;J[1,2]=2*w/r
 J[2,0]=v*w/r**2;J[2,1]=-w/r;J[2,2]=-v/r
 for k,d in enumerate([dr,dt]):
  row=1+k;J[row]+=A*d/m*gu
  J[row,3]-=A*u*d/m**2
  for l,e in enumerate([dr,dt]):J[row,5+l]+=-A*u/m*((1 if k==l else 0)-d*e)/q
 J[3]=-A/c*gu
 J[4,0]=a*(-2*w*w/r**3+6/r**4)+2*b*v*w/r**3;J[4,1]=-b*w/r**2;J[4,2]=2*a*w/r**2-b*v/r**2;J[4,5]=w*w/r**2-2/r**3;J[4,6]=-v*w/r**2
 J[5,0]=-b*w/r**2;J[5,2]=b/r;J[5,4]=-1;J[5,6]=w/r
 J[6,0]=2*a*w/r**2-b*v/r**2;J[6,1]=b/r;J[6,2]=-2*a/r;J[6,5]=-2*w/r;J[6,6]=v/r
 J[7]=-A*q/m**2*gu;J[7,3]+=2*A*u*q/m**3;J[7,5]-=A*u*a/(q*m**2);J[7,6]-=A*u*b/(q*m**2)
 return J
