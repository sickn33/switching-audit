"""Multiple shooting with longitude span fixed and homotopy amplitude unknown."""
from rotating_ms import *
from scipy.sparse import hstack,vstack,csr_matrix

@lru_cache(20)
def parameter_map(A,c,beta,n):
 y=ca.SX.sym('y',8);u=ca.SX.sym('u');f,J=build(A,c,beta)(y,u)
 return ca.Function('canonicalParameter',[y,u],[f,J,ca.jacobian(f,u)]).map(n)

def parameter_dynamics(y,A,c,u,beta):
 n=y.shape[1]
 from canonical_kernel import mapped_kernel
 f,J,fu=mapped_kernel(n)(y,np.asarray(u).reshape(1,-1),[A,c,beta])
 return np.array(f),np.array(J).reshape(8,n,8).transpose(0,2,1),np.array(fu)

@lru_cache(20)
def native_parameter_integrator(A,c,beta):
 from native_soft_integrator import NativeSoftIntegrator
 from canonical_kernel import kernel
 y=ca.SX.sym('y',8);u=ca.SX.sym('u');q=ca.SX.sym('q')
 f=kernel()(y,u+q,ca.vertcat(A,c,beta))[0]
 fun=ca.Function('nativeAmplitudeParameter',[y,u,q],[f,ca.jacobian(f,y),ca.jacobian(f,q)])
 return NativeSoftIntegrator(fun)

def propagate_parameter(Y,lengths,u,du,A,c,beta,stm=True,rtol=2e-12):
 if not stm:return propagate(Y,lengths,u,A,c,beta,False,rtol)[0],None,None
 if os.environ.get('APOPHIS_PARAMETER_GROUPS','1')!='1':
  return _propagate_parameter_block(Y,lengths,u,du,A,c,beta,stm,rtol)
 n=Y.shape[1];u=np.asarray(u);du=np.asarray(du);lengths=np.asarray(lengths)
 ends=np.empty_like(Y);P=np.empty((8,8,n));Q=np.empty_like(Y)
 coast=np.flatnonzero((u==0)&(du==0));active=np.flatnonzero((u!=0)|(du!=0))
 if len(coast):
  from coast_map import coast_map
  ee,pp,_=coast_map(Y[:,coast],lengths[coast],beta,True);ends[:,coast]=ee;P[:,:,coast]=pp;Q[:,coast]=0
 groups=np.digitize(Y[0]/(1+Y[1]),[1.2,2.,5.,15.,40.])
 for group in np.unique(groups[active]):
  indices=active[groups[active]==group]
  for ix in np.array_split(indices,max(1,int(np.ceil(len(indices)/512)))):
   ee,pp,qq=_propagate_parameter_block(Y[:,ix],lengths[ix],u[ix],du[ix],A,c,beta,True,rtol)
   ends[:,ix]=ee;P[:,:,ix]=pp;Q[:,ix]=qq
 return ends,P,Q

def _propagate_parameter_block(Y,lengths,u,du,A,c,beta,stm=True,rtol=2e-12):
 n=Y.shape[1]
 if not stm:return propagate(Y,lengths,u,A,c,beta,False,rtol)[0],None,None
 if os.environ.get('APOPHIS_NATIVE_SHOOTING','0')=='1':
  ends,P,Q=native_parameter_integrator(float(A),float(c),float(beta)).propagate(Y,lengths,u,0.,True,rtol)
  return ends,P,Q*np.asarray(du)
 z0=np.vstack([Y,np.repeat(np.eye(8)[:,:,None],n,axis=2).reshape(64,n),np.zeros((8,n))])
 def rhs(t,z):
  z=z.reshape(80,n);f,J,fu=parameter_dynamics(z[:8],A,c,u,beta);Pdot=np.einsum('ijn,jkn->ikn',J,z[8:72].reshape(8,8,n));qh=np.einsum('ijn,jn->in',J,z[72:])+fu*du
  return (np.vstack([f,Pdot.reshape(64,n),qh])*lengths).ravel()
 evaluations=0
 def bounded_rhs(t,z):
  nonlocal evaluations
  evaluations+=1
  if evaluations>5000:raise RuntimeError('Parameter trial exceeded 5000 evaluations; reduce step or remesh.')
  return rhs(t,z)
 q=solve_ivp(bounded_rhs,[0,1],z0.ravel(),method='DOP853',rtol=rtol,atol=rtol*.01)
 if not q.success:raise RuntimeError(q.message)
 z=q.y[:,-1].reshape(80,n);return z[:8],z[8:72].reshape(8,8,n),z[72:]

ANGLE_TANGENT={}
def angle_jacobian(Y,dur,u,du,ends,P,Q,A,c,R,beta,owner,frac,Etarget,scale=100.):
 n=Y.shape[1];k=len(dur);switchix=np.where(np.diff(owner)!=0)[0]
 dp=dynamics(ends,A,c,u,beta)*(dur[owner]*frac);J,B,GS=shooting_jacobian(Y,ends,P,dp,A,c,R,beta,owner,switchix,k,Etarget,u[-1]);qh=np.r_[np.zeros(4),Q[:,:-1].ravel(order='F'),B@Q[:,-1],np.einsum('si,is->s',GS,Q[:,switchix])];qh[4+8*(n-1)+4]+=c*float(switching(ends[:,-1:],c)[0])*du[-1];last=np.r_[np.zeros(8*n),dur/scale,0.]
 return vstack([hstack([J,csr_matrix(qh[:,None])]),csr_matrix(last[None,:])]).tocsc()

def newton_scaling(Y,k,c):
 n=Y.shape[1];weights=np.ones(8*n+k+1);columns=np.ones_like(weights)
 if os.environ.get('APOPHIS_SCALED_NEWTON','1')=='1':
  floors=np.array([1.,1.,1.,1.,.001,.01,.01,1.])[:,None];scales=np.maximum(abs(Y),floors)
  columns[:8*n]=scales.ravel(order='F');weights[4:4+8*(n-1)]=(1/scales[:,1:]).ravel(order='F');weights[8*n+1:8*n+k]=c
 return weights,columns

def solve_angle(Y,dur,h,target,A,c,R,beta,owner,frac,uold,unew,maxiter=10,Etarget=0.):
 n=Y.shape[1];k=len(dur);switchix=np.where(np.diff(owner)!=0)[0];du=(unew-uold)[owner];z=np.r_[Y.ravel(order='F'),np.log(dur),h];scale=100.;slow_steps=0
 for it in range(maxiter):
  Y=z[:8*n].reshape(8,n,order='F');dur=np.exp(z[8*n:-1]);h=z[-1];u=((1-h)*uold+h*unew)[owner];
  try:ends,P,Q=propagate_parameter(Y,dur[owner]*frac,u,du,A,c,beta)
  except (RuntimeError,ValueError,FloatingPointError) as error:
   print('INTEGRATION_REJECTED',str(error),flush=True);return Y,dur,h,False
  res=np.r_[residual(Y,ends,A,c,R,beta,switchix,Etarget,u[-1]), (dur.sum()-target)/scale];weights,columns=newton_scaling(Y,k,c);norm=np.linalg.norm(res*weights);print('ANGLE_ITER',it,'h',h,'res',max(abs(res)),flush=True)
  JJ=angle_jacobian(Y,dur,u,du,ends,P,Q,A,c,R,beta,owner,frac,Etarget);scaled_J=JJ.multiply(weights[:,None]).multiply(columns[None,:]).tocsc();factor=splu(scaled_J)
  if max(abs(res))<1e-9:
   tangent_rhs=np.zeros(len(res));tangent_rhs[-1]=1/scale;tangent=columns*factor.solve(tangent_rhs*weights)
   ANGLE_TANGENT.update(tanY=tangent[:8*n].reshape(8,n,order='F'),tandur=dur*tangent[8*n:-1],tanh=tangent[-1],newton_iterations=it)
   print('TANGENT_RESIDUAL',np.max(abs(JJ@tangent-tangent_rhs)),flush=True)
   return Y,dur,h,True
  step=columns*factor.solve(-res*weights);alpha=min(1.,1./max(1.,max(abs(step[8*n:-1]))),.2/max(.2,abs(step[-1])));accepted=False
  for trial in range(14):
   zz=z+alpha*step;yy=zz[:8*n].reshape(8,n,order='F');dd=np.exp(zz[8*n:-1]);hh=zz[-1];uu=((1-hh)*uold+hh*unew)[owner]
   if min(yy[0])>0 and min(1+yy[1])>0 and min(yy[3])>0 and float(os.environ.get('APOPHIS_HOMOTOPY_MIN','-.1'))<hh<1.1:
    try:
     ee,_,_=propagate_parameter(yy,dd[owner]*frac,uu,du,A,c,beta,False);rr=np.r_[residual(yy,ee,A,c,R,beta,switchix,Etarget,uu[-1]),(dd.sum()-target)/scale]
     if np.linalg.norm(rr*weights)<norm*(1-1e-4*alpha):accepted=True;break
    except Exception:pass
   alpha*=.5
  print('ANGLE_ALPHA',alpha,accepted,flush=True)
  if not accepted:return Y,dur,h,False
  slow_steps=slow_steps+1 if alpha<.1 else 0
  if slow_steps>=3:
   print('CORRECTOR_REDUCE_CONTINUATION_STEP',flush=True);return Y,dur,h,False
  z=zz
 return Y,dur,h,False
