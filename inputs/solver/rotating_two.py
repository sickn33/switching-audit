from rotating_pmp import *
from scipy.integrate import cumulative_trapezoid
from types import SimpleNamespace

def system(A,c,beta,h,delta,mode):
 y=ca.SX.sym('y',8);p,a,b,m,lp,la,lb,lm=ca.vertsplit(y);W=1+a;r=p/W;v=b/ca.sqrt(p);w=W/ca.sqrt(p)
 pv=r*w*lb;pw=2*r*r*w*lp+2*r*w*la+r*v*lb;S=-ca.sqrt(pv*pv+pw*pw)/m-lm/c;dt=p**1.5/W**2
 ctrl=(1-h)*S-h*delta*ca.logsumexp(ca.vertcat(0,-S/delta))+h*delta*np.log(2) if mode else 0
 K=-b*la+a*lb+dt*(beta+A*ctrl);d=ca.gradient(K,y);f=ca.vertcat(d[4:],-d[:4]);fn=ca.Function('dy',[y],[f]);jn=ca.Function('jy',[y],[ca.jacobian(f,y)])
 @lru_cache(12)
 def maps(n):return fn.map(n),jn.map(n)
 def fun(y):return np.asarray(maps(y.shape[1])[0](y))
 def jac(y):return np.asarray(maps(y.shape[1])[1](y)).reshape(8,y.shape[1],8).transpose(0,2,1)
 return fun,jac

def convert(y):
 r,v,w,m,pr,pv,pw,pm=y;p=(r*w)**2;a=r*w*w-1;b=r*v*w;lb=pv/(r*w);la=(pw-r*v*lb-r/w*(pr-v*w*lb))/(r*w);lp=(pr-v*w*lb-w*w*la)/(2*r*w*w)
 return np.array([p,a,b,m,lp,la,lb,pm])

def boundary(ya,yb,par,A,c,R,beta):
 p,a,b,m,lp,la,lb,lm=yb[8:];W=1+a;r=p/W;v=b/np.sqrt(p);w=W/np.sqrt(p);pv=r*w*lb;pw=2*r*r*w*lp+2*r*w*la+r*v*lb;H=(-b*la+a*lb)/(p**1.5/W**2)+beta
 z=yb[:8];pp,aa,bb,mm,lpp,laa,lbb,lmm=z;rr=pp/(1+aa);vv=bb/np.sqrt(pp);ww=(1+aa)/np.sqrt(pp);ss=-np.hypot(rr*ww*lbb,2*rr*rr*ww*lpp+2*rr*ww*laa+rr*vv*lbb)/mm-lmm/c
 return np.r_[ya[:4]-[1,0,0,1],r/R-1,(a*a+b*b-1)/p/(2/R),(pv*w-pw*v)/(np.hypot(v,w)/c),lm+1,H/(A/c),yb[:8]-ya[8:],ss]

def solve(seed,A,c,R,beta,h=0,delta=.01,tol=1e-6):
 f0,j0=system(A,c,beta,h,delta,1);f1,j1=system(A,c,beta,h,delta,0)
 def fun(x,y,p):return np.vstack([p[0]*f0(y[:8]),p[1]*f1(y[8:])])
 def jac(x,y,p):
  n=y.shape[1];jy=np.zeros((16,16,n));jp=np.zeros((16,2,n));jy[:8,:8]=p[0]*j0(y[:8]);jy[8:,8:]=p[1]*j1(y[8:]);jp[:8,0]=f0(y[:8]);jp[8:,1]=f1(y[8:]);return jy,jp
 return solve_bvp(fun,lambda a,b,p:boundary(a,b,p,A,c,R,beta),seed.x,seed.y,p=seed.p,tol=tol,bc_tol=1e-9,fun_jac=jac,max_nodes=80000,verbose=2)

if __name__=='__main__':
 s=np.load(OUT/'sundman_indirect.npz');A=float(s['A']);c=float(s['c']);R=float(s['R']);beta=float(s['beta']);grid=np.linspace(0,1,9001);ys=[];sp=[]
 for i in range(2):
  y=s['y'][8*i:8*i+8];theta=np.r_[0,cumulative_trapezoid(y[2]*np.sqrt(y[0]),s['x']*s['p'][i])];sp.append(theta[-1]);ys.append(CubicSpline(theta/theta[-1],convert(y),axis=1)(grid))
 seed=SimpleNamespace(x=grid,y=np.vstack(ys),p=np.array(sp))
 sol=solve(seed,A,c,R,beta,0,.01)
 print('FULLBURN',sol.status,sol.p,len(sol.x),flush=True)
 np.savez(OUT/'rotating_two_full.npz',x=sol.x,y=sol.y,p=sol.p,status=sol.status,A=A,c=c,R=R,beta=beta)
 if sol.status==0:
  h=0;step=.05
  while h<1:
   target=min(1,h+step);print('HOMOTOPY',target,flush=True);ss=solve(sol,A,c,R,beta,target,.01,1e-5)
   if ss.status==0 and min(ss.p)>0:
    sol=ss;h=target;step=min(.1,step*1.3);np.savez(OUT/'rotating_two_homotopy.npz',x=sol.x,y=sol.y,p=sol.p,status=sol.status,h=h,delta=.01,A=A,c=c,R=R,beta=beta)
   else:
    step*=.5
    if step<1e-4:break
