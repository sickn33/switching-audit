from rotating_two import *
from scipy.sparse import lil_matrix,csc_matrix
from scipy.sparse.linalg import splu
from scipy.optimize import brentq
import os
SOLVE_DIAGNOSTICS={}
PMP_INITIAL_H=os.environ.get('APOPHIS_INITIAL_H','0')=='1'

@lru_cache(8)
def build(A,c,beta):
 y=ca.SX.sym('y',8);u=ca.SX.sym('u');p,a,b,m,lp,la,lb,lm=ca.vertsplit(y);W=1+a;r=p/W;v=b/ca.sqrt(p);w=W/ca.sqrt(p);pv=r*w*lb;pw=2*r*r*w*lp+2*r*w*la+r*v*lb
 S=-ca.sqrt(pv*pv+pw*pw)/m-lm/c;K=-b*la+a*lb+p**1.5/W**2*(beta+A*u*S);d=ca.gradient(K,y);f=ca.vertcat(d[4:],-d[:4]);fun=ca.Function('canonicalFixed',[y,u],[f,ca.jacobian(f,y)])
 return fun
@lru_cache(20)
def mapped(A,c,beta,n):return build(A,c,beta).map(n)
def dynamics(y,A,c,u,beta,withjac=False):
 n=y.shape[1]
 from canonical_kernel import mapped_kernel,mapped_rhs
 if not withjac:return np.array(mapped_rhs(n)(y,np.asarray(u).reshape(1,-1),[A,c,beta]))
 f,J,_=mapped_kernel(n)(y,np.asarray(u).reshape(1,-1),[A,c,beta]);f=np.asarray(f)
 return (f,np.asarray(J).reshape(8,n,8).transpose(0,2,1)) if withjac else f

def switching(y,c):
 p,a,b,m,lp,la,lb,lm=y;r=p/(1+a);v=b/np.sqrt(p);w=(1+a)/np.sqrt(p);return -np.sqrt((r*w*lb)**2+(2*r*r*w*lp+2*r*w*la+r*v*lb)**2)/m-lm/c

def switch_gradient(y,c):
 return np.array([np.imag(switching(y.astype(complex)+np.eye(8)[i]*1e-25j,c))/1e-25 for i in range(8)])

def switch_gradients(Y,c):
 """Vectorized complex-step derivatives, identical to the scalar reference."""
 Y=np.asarray(Y);result=np.empty((Y.shape[1],8))
 for i in range(8):
  perturbed=Y.astype(complex);perturbed[i]+=1e-25j
  result[:,i]=np.imag(switching(perturbed,c))/1e-25
 return result

def propagate(Y,dur,modes,A,c,beta,stm=False,rtol=1e-10):
 modes=np.asarray(modes);dur=np.asarray(dur);coasts=np.flatnonzero(modes==0)
 if not len(coasts) or os.environ.get('APOPHIS_KEPLER_COAST','1')!='1':
  return _propagate_general(Y,dur,modes,A,c,beta,stm,rtol)
 from coast_map import coast_map
 n=Y.shape[1];ends=np.empty_like(Y);P=np.empty((8,8,n)) if stm else None
 ee,pp,_=coast_map(Y[:,coasts],dur[coasts],beta,stm);ends[:,coasts]=ee
 if stm:P[:,:,coasts]=pp
 active=np.flatnonzero(modes!=0)
 if len(active):
  ee,pp=_propagate_general(Y[:,active],dur[active],modes[active],A,c,beta,stm,rtol);ends[:,active]=ee
  if stm:P[:,:,active]=pp
 return ends,P

@lru_cache(32)
def native_binary_integrator(A,c,beta):
 from native_soft_integrator import NativeSoftIntegrator
 y=ca.SX.sym('y',8);u=ca.SX.sym('u');q=ca.SX.sym('q')
 f,J=build(A,c,beta)(y,u)
 return NativeSoftIntegrator(ca.Function('nativeBinaryKernel',[y,u,q],[f,J,ca.SX.zeros(8,1)]))

def _propagate_general(Y,dur,modes,A,c,beta,stm=False,rtol=1e-10):
 if os.environ.get('APOPHIS_NATIVE_SHOOTING','0')=='1':
  ends,P,_=native_binary_integrator(A,c,beta).propagate(Y,dur,modes,0.,stm,rtol)
  return ends,P
 n=Y.shape[1]
 if n<=512:return _propagate_block(Y,dur,modes,A,c,beta,stm,rtol)
 ends=np.empty_like(Y);P=np.empty((8,8,n)) if stm else None
 groups=np.digitize(Y[0]/(1+Y[1]),[1.2,2.,5.,15.,40.])
 for group in np.unique(groups):
  ids=np.flatnonzero(groups==group)
  for ix in np.array_split(ids,max(1,int(np.ceil(len(ids)/512)))):
   ee,pp=_propagate_block(Y[:,ix],np.asarray(dur)[ix],np.asarray(modes)[ix],A,c,beta,stm,rtol)
   ends[:,ix]=ee
   if stm:P[:,:,ix]=pp
 return ends,P

def _propagate_block(Y,dur,modes,A,c,beta,stm=False,rtol=1e-10):
 n=Y.shape[1]
 if stm:
  z0=np.vstack([Y,np.repeat(np.eye(8)[:,:,None],n,axis=2).reshape(64,n)])
  def rhs(t,z):
   z=z.reshape(72,n);g,J=dynamics(z[:8],A,c,modes,beta,True);dp=np.einsum('ijn,jkn->ikn',J,z[8:].reshape(8,8,n));return np.vstack([g,dp.reshape(64,n)]).__mul__(dur).ravel()
 else:
  z0=Y
  def rhs(t,z):return (dynamics(z.reshape(8,n),A,c,modes,beta)*dur).ravel()
 raw_rhs=rhs;evaluations=0
 def bounded_rhs(t,z):
  nonlocal evaluations
  evaluations+=1
  if evaluations>5000:raise RuntimeError('Trial integration exceeded 5000 evaluations; reduce step or remesh.')
  return raw_rhs(t,z)
 sol=solve_ivp(bounded_rhs,(0,1),z0.ravel(),method='DOP853',rtol=rtol,atol=rtol*.01)
 if not sol.success:raise RuntimeError(sol.message)
 z=sol.y[:,-1].reshape(72 if stm else 8,n)
 return z[:8],z[8:].reshape(8,8,n) if stm else None

def terminal(y,A,c,R,beta,Etarget=0.,ufinal=0.):
 p,a,b,m,lp,la,lb,lm=y;W=1+a;r=p/W;v=b/np.sqrt(p);w=W/np.sqrt(p);pv=r*w*lb;pw=2*r*r*w*lp+2*r*w*la+r*v*lb
 S=-np.sqrt(pv*pv+pw*pw)/m-lm/c
 return np.r_[r/R-1,((a*a+b*b-1)/p-Etarget)/(2/R+Etarget),(pv*w-pw*v)/(np.hypot(v,w)/c),lm+1,((-b*la+a*lb)/(p**1.5/W**2)+beta+A*ufinal*S)/(A/c)]

@lru_cache(32)
def terminal_jacobian_function(A,c,R,beta,Etarget=0.,ufinal=0.):
 y=ca.SX.sym('y',8);p,a,b,m,lp,la,lb,lm=ca.vertsplit(y);W=1+a;r=p/W;v=b/ca.sqrt(p);w=W/ca.sqrt(p)
 pv=ca.sqrt(p)*lb;pw=2*p**1.5/W*lp+2*ca.sqrt(p)*la+ca.sqrt(p)*b/W*lb
 S=-ca.sqrt(pv*pv+pw*pw)/m-lm/c
 out=ca.vertcat(r/R-1,((a*a+b*b-1)/p-Etarget)/(2/R+Etarget),(pv*w-pw*v)/(ca.sqrt(v*v+w*w)/c),lm+1,((-b*la+a*lb)/(p**1.5/W**2)+beta+A*ufinal*S)/(A/c))
 return ca.Function('terminalExact',[y],[out,ca.jacobian(out,y)])

def residual(Y,ends,A,c,R,beta,switchix,Etarget=0.,ufinal=0.):
 out=np.r_[Y[:4,0]-[1,0,0,1],(ends[:,:-1]-Y[:,1:]).ravel(order='F'),terminal(ends[:,-1],A,c,R,beta,Etarget,ufinal),switching(ends[:,switchix],c)]
 if PMP_INITIAL_H:out[8*Y.shape[1]]=c*(float(switching(Y[:,:1],c)[0])+beta/A)
 return out

def shooting_jacobian(Y,ends,P,dp,A,c,R,beta,owner,switchix,k,Etarget=0.,ufinal=0.):
 from scipy.sparse import coo_matrix
 n=Y.shape[1];idx=np.arange(n-1);r0=4+8*idx
 rows=[np.arange(4),np.broadcast_to(r0[:,None,None]+np.arange(8)[None,:,None],(n-1,8,8)).ravel(),(r0[:,None]+np.arange(8)).ravel(),(r0[:,None]+np.arange(8)).ravel()]
 cols=[np.arange(4),np.broadcast_to(8*idx[:,None,None]+np.arange(8)[None,None,:],(n-1,8,8)).ravel(),(8*(idx+1)[:,None]+np.arange(8)).ravel(),np.repeat(8*n+owner[:-1],8)]
 vals=[np.ones(4),P[:,:,:-1].transpose(2,0,1).ravel(),-np.ones(8*(n-1)),dp[:,:-1].T.ravel()]
 row=4+8*(n-1);yb=ends[:,-1];_,B=terminal_jacobian_function(float(A),float(c),float(R),float(beta),float(Etarget),float(ufinal))(yb);B=np.array(B)
 rows.extend([np.repeat(row+np.arange(5),8),row+np.arange(5)]);cols.extend([np.tile(8*(n-1)+np.arange(8),5),np.full(5,8*n+owner[-1])]);vals.extend([(B@P[:,:,-1]).ravel(),B@dp[:,-1]])
 GS=switch_gradients(ends[:,switchix],c);sp=np.einsum('si,ijs->sj',GS,P[:,:,switchix]);sd=np.einsum('si,is->s',GS,dp[:,switchix]);sr=row+5+np.arange(len(switchix))
 rows.extend([np.repeat(sr,8),sr]);cols.extend([(8*switchix[:,None]+np.arange(8)).ravel(),8*n+owner[switchix]]);vals.extend([sp.ravel(),sd])
 J=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(8*n+k,8*n+k)).tocsc()
 if PMP_INITIAL_H:
  J=J.tolil();J[8*n,:]=0;J[8*n,:8]=c*switch_gradient(Y[:,0],c);J=J.tocsc();B[4]=0
 return J,B,GS

def solve_ms(Y,dur,modes,A,c,R,beta,owner,frac,maxiter=30,tol=1e-10,Etarget=0.):
 import os
 checkpoint=os.environ.get('APOPHIS_CHECKPOINT_PREFIX','rotating_ms_checkpoint')
 slow=0;n=Y.shape[1];k=len(dur);switchix=np.where(np.diff(owner)!=0)[0];modes=np.array(modes);z=np.r_[Y.ravel(order='F'),np.log(dur)]
 for it in range(maxiter):
  Y=z[:8*n].reshape(8,n,order='F');dur=np.exp(z[8*n:]);ends,P=propagate(Y,dur[owner]*frac,modes,A,c,beta,True,rtol=2e-12);res=residual(Y,ends,A,c,R,beta,switchix,Etarget,modes[-1]);from angle_ms import newton_scaling
  weights,columns=newton_scaling(Y,k,c);weights=weights[:-1];columns=columns[:-1];norm=np.linalg.norm(res*weights);print('ITER',it,'res',max(abs(res)),'norm',norm,'phases',n,flush=True)
  np.savez(OUT/(checkpoint+'.tmp.npz'),Y=Y,dur=dur,modes=modes,owner=owner,frac=frac,A=A,c=c,R=R,beta=beta,residual=max(abs(res)))
  (OUT/(checkpoint+'.tmp.npz')).replace(OUT/(checkpoint+'.npz'))
  if max(abs(res))<tol:
   SOLVE_DIAGNOSTICS.update(iterations=it);return Y,dur,True
  dp=dynamics(ends,A,c,modes,beta)*(dur[owner]*frac)
  J,_,_=shooting_jacobian(Y,ends,P,dp,A,c,R,beta,owner,switchix,k,Etarget,modes[-1])
  scaled_J=J.multiply(weights[:,None]).multiply(columns[None,:]).tocsc();step=columns*splu(scaled_J).solve(-res*weights);alpha=min(1.,1./max(1.,max(abs(step[8*n:]))));accepted=False
  for trial in range(12):
   zz=z+alpha*step;yy=zz[:8*n].reshape(8,n,order='F');dd=np.exp(zz[8*n:])
   if min(yy[0])>0 and min(1+yy[1])>0 and min(yy[3])>0:
    try:
     ee,_=propagate(yy,dd[owner]*frac,modes,A,c,beta,rtol=2e-12);rr=residual(yy,ee,A,c,R,beta,switchix,Etarget,modes[-1])
     if np.linalg.norm(rr*weights)<norm*(1-1e-4*alpha):accepted=True;break
    except Exception:pass
   alpha*=.5
  print('ALPHA',alpha,'accepted',accepted,flush=True)
  if not accepted:return Y,dur,False
  slow=slow+1 if alpha<.1 else 0
  if os.environ.get('APOPHIS_ABORT_SLOW','0')=='1' and slow>=3:return Y,dur,False
  z=zz
 return Y,dur,False


if __name__=='__main__':
 s=np.load(OUT/sys.argv[1]);A=float(s['A']);c=float(s['c']);R=float(s['R']);beta=float(s['beta']);span=s['p'];grid=np.r_[s['x']*span[0],span[0]+s['x'][1:]*span[1]];y=np.column_stack([s['y'][:8],s['y'][8:,1:]]);cv=CubicSpline(grid,y,axis=1);dense=np.linspace(0,grid[-1],int(grid[-1]/.02)+1);ss=switching(cv(dense),c);roots=[brentq(lambda t:switching(cv(t),c),dense[i],dense[i+1]) for i in np.where(ss[:-1]*ss[1:]<0)[0]];cuts=np.r_[0,roots,grid[-1]];dur=np.diff(cuts);starts=[];owner=[];frac=[];modes=[]
 for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
  count=max(1,int(np.ceil((b-a)/.7)));starts.extend(np.linspace(a,b,count+1)[:-1]);owner.extend([i]*count);frac.extend([1/count]*count);modes.extend([int(switching(cv((a+b)/2),c)<0)]*count)
 Y=cv(starts);owner=np.array(owner);frac=np.array(frac);modes=np.array(modes);print('INITIAL',len(dur),'arcs',len(starts),'nodes',flush=True)
 Y,dur,success=solve_ms(Y,dur,modes,A,c,R,beta,owner,frac,maxiter=40);np.savez(OUT/'rotating_ms_result.npz',Y=Y,dur=dur,modes=modes,owner=owner,frac=frac,success=success,A=A,c=c,R=R,beta=beta)
 print('RESULT',success,flush=True)
