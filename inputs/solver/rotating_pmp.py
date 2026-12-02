"""Canonical PMP in rotating eccentricity coordinates; no averaged dynamics."""
import casadi as ca
import numpy as np
from scipy.integrate import solve_ivp,solve_bvp
from scipy.interpolate import CubicSpline
from functools import lru_cache
from bvp import OUT
import sys

def canonical(A,c,beta,delta):
 y=ca.SX.sym('y',8);p,a,b,m,lp,la,lb,lm=ca.vertsplit(y);W=1+a;r=p/W;v=b/ca.sqrt(p);w=W/ca.sqrt(p)
 pv=r*w*lb;pw=2*r*r*w*lp+2*r*w*la+r*v*lb
 S=-ca.sqrt(pv*pv+pw*pw)/m-lm/c;dt=p**1.5/W**2
 base=-b*la+a*lb
 K=base+dt*(beta-A*delta*ca.logsumexp(ca.vertcat(0,-S/delta))+A*delta*np.log(2))
 Kc=base+beta*dt
 f=ca.vertcat(ca.gradient(K,y)[4:],-ca.gradient(K,y)[:4]);fc=ca.vertcat(ca.gradient(Kc,y)[4:],-ca.gradient(Kc,y)[:4])
 fn=ca.Function('dyn',[y],[f]);jn=ca.Function('jacobianRotating',[y],[ca.jacobian(f,y)]);coast=ca.Function('coast',[y],[fc]);sw=ca.Function('switch',[y],[S]);kh=ca.Function('ham',[y],[K/dt])
 @lru_cache(20)
 def mapped(n):return fn.map(n),jn.map(n)
 def fun(y):return np.asarray(mapped(y.shape[1])[0](y))
 def jac(y):return np.asarray(mapped(y.shape[1])[1](y)).reshape(8,y.shape[1],8).transpose(0,2,1)
 return fun,jac,coast,sw,kh

def solve(source,delta=1e-3):
 s=np.load(OUT/source);A=float(s['A']);c=float(s['c']);R=float(s['R']);beta=float(s['beta']);N=int(s['N']);Lf=float(s['Lf']);grid=s['grid']*Lf
 y=np.vstack([s['x'],np.column_stack([s['p0'],s['costates']])]);fun,jac,coast,sw,kh=canonical(A,c,beta,delta)
 def event(L,y):return y[0]/(1+y[1])-R
 event.terminal=True;event.direction=1
 tail=solve_ivp(lambda L,y:np.asarray(coast(y)).ravel(),(Lf,Lf+5),y[:,-1],events=event,rtol=1e-10,atol=1e-12,dense_output=True,max_step=.01)
 if not len(tail.t_events[0]):raise RuntimeError('coast did not reach SOI')
 Lend=tail.t[-1];tg=np.linspace(Lf,Lend,201);grid=np.r_[grid,tg[1:]];y=np.column_stack([y,tail.sol(tg[1:])]);grid/=Lend
 def bc(ya,yb,length):
  p,a,b,m,lp,la,lb,lm=yb;W=1+a;r=p/W;v=b/np.sqrt(p);w=W/np.sqrt(p);pv=r*w*lb;pw=2*r*r*w*lp+2*r*w*la+r*v*lb
  return np.r_[ya[:4]-[1,0,0,1],r/R-1,(a*a+b*b-1)/p/(2/R),(pv*w-pw*v)/(np.hypot(v,w)/c),lm+1,float(kh(yb))/(A/c)]
 sol=solve_bvp(lambda x,y,p:p[0]*fun(y),bc,grid,y,p=[Lend],fun_jac=lambda x,y,p:(p[0]*jac(y),fun(y)[:,None,:]),tol=1e-5,bc_tol=1e-8,max_nodes=50000,verbose=2)
 print('RESULT',sol.status,sol.p,len(sol.x),'BC',max(abs(bc(sol.y[:,0],sol.y[:,-1],sol.p))),flush=True)
 np.savez(OUT/'rotating_pmp.npz',x=sol.x,y=sol.y,p=sol.p,status=sol.status,A=A,c=c,R=R,beta=beta,delta=delta)
if __name__=='__main__':solve(sys.argv[1],float(sys.argv[2]) if len(sys.argv)>2 else .001)
