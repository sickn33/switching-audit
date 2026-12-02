"""Multiple shooting with one isolated tangency to the upper radius bound.

Minimization convention: lambda+ = lambda- - eta * grad(r/Rc - 1),
eta >= 0. The contact time is free, r=Rc and vr=0. Outside the contact
the original canonical PMP and binary minimization remain unchanged.
This solver does not certify or publish a campaign result.
"""
from functools import lru_cache
import numpy as np
import os
import casadi as ca
from scipy.sparse import hstack,vstack,csr_matrix,coo_matrix
from scipy.sparse.linalg import splu
import rotating_ms as rm
from angle_ms import newton_scaling

@lru_cache(32)
def contact_kernel(radius):
    y=ca.SX.sym('contactY',8);eta=ca.SX.sym('eta')
    p,a,b,m=ca.vertsplit(y[:4]);W=1+a
    g=p/(radius*W)-1
    jump=ca.vertcat(ca.SX.zeros(4),-eta*ca.gradient(g,y[:4]))
    conditions=ca.vertcat(g,b*ca.sqrt(radius/p))
    return ca.Function('contactKernel',[y,eta],[jump,ca.SX.eye(8)+ca.jacobian(jump,y),ca.jacobian(jump,eta),conditions,ca.jacobian(conditions,y)])

def residual(s,Y,ends,eta,radius,initial_h=False):
    j=int(s['contact_after_segment']);u=s['modes'];c=float(s['c'])
    continuity=ends[:,:-1]-Y[:,1:]
    vals=contact_kernel(float(radius))(ends[:,j],eta)
    continuity[:,j]+=np.array(vals[0]).ravel()
    switches=np.flatnonzero(np.diff(s['owner'])!=0)
    switches=switches[switches!=j]
    result=np.r_[Y[:4,0]-[1,0,0,1],continuity.ravel(order='F'),
                 rm.terminal(ends[:,-1],float(s['A']),c,float(s['R']),float(s['beta']),float(s['Etarget']),u[-1]),
                 rm.switching(ends[:,switches],c),np.array(vals[3]).ravel()]
    if initial_h:result[8*Y.shape[1]]=rm.terminal(Y[:,0],float(s['A']),c,float(s['R']),float(s['beta']),float(s['Etarget']),u[0])[4]
    return result

def jacobian(s,Y,ends,P,dur,eta,radius,initial_h=False):
    n=Y.shape[1];k=len(dur);j=int(s['contact_after_segment']);u=s['modes'];owner=s['owner']
    A,c,R,beta,E=[float(s[key]) for key in ('A','c','R','beta','Etarget')]
    switches=np.flatnonzero(np.diff(s['owner'])!=0)
    switches=switches[switches!=j]
    assert len(switches)==k-2,'Exactly one equal-control contact boundary is required.'
    dp=rm.dynamics(ends,A,c,u,beta)*(dur[owner]*s['frac'])
    J,_,_=rm.shooting_jacobian(Y,ends,P,dp,A,c,R,beta,owner,switches,k,E,u[-1])
    # rm allocates one row per arc junction; the contact is not a switch.
    J=J[:-1,:].tocsc();row=4+8*j
    if initial_h:
        J=J.tolil()
        J[8*n,:]=0.;J[8*n,:8]=np.array(rm.terminal_jacobian_function(A,c,R,beta,E,u[0])(Y[:,0])[1])[4]
    vals=contact_kernel(float(radius))(ends[:,j],eta)
    M=np.array(vals[1]);deta=np.array(vals[2]).ravel();C=np.array(vals[4])
    correction=M-np.eye(8)
    patch_rows=np.r_[np.repeat(row+np.arange(8),8),row+np.arange(8)]
    patch_cols=np.r_[np.tile(8*j+np.arange(8),8),np.full(8,8*n+owner[j])]
    patch_values=np.r_[(correction@P[:,:,j]).ravel(),correction@dp[:,j]]
    J=J.tocsc()+coo_matrix((patch_values,(patch_rows,patch_cols)),shape=J.shape).tocsc()
    extra=np.zeros(J.shape[0]);extra[row:row+8]=deta
    J=hstack([J.tocsr(),csr_matrix(extra[:,None])])
    last=np.zeros((2,8*n+k+1));last[:,8*j:8*j+8]=C@P[:,:,j]
    last[:,8*n+owner[j]]=C@dp[:,j]
    return vstack([J,csr_matrix(last)]).tocsc()

def radius_derivative(s,Y,ends,eta,radius):
    """Exact partial derivative for the auxiliary contact radius only."""
    j=int(s['contact_after_segment']);y=ends[:,j]
    result=np.zeros_like(residual(s,Y,ends,eta,radius))
    jump=np.array(contact_kernel(float(radius))(y,eta)[0]).ravel()
    result[4+8*j:4+8*j+8]=-jump/radius
    result[-2]=-y[0]/(radius**2*(1+y[1]))
    result[-1]=y[2]*np.sqrt(radius/y[0])/(2*radius)
    return result

def solve(s,radius,maxiter=25,tol=1e-9,checkpoint=None):
    n=s['Y'].shape[1];k=len(s['dur']);owner=s['owner'];frac=s['frac'];u=s['modes']
    A,c,beta=[float(s[key]) for key in ('A','c','beta')]
    z=np.r_[s['Y'].ravel(order='F'),np.log(s['dur']),float(s.get('contact_multiplier',0))];slow=0;rtol=float(os.environ.get('APOPHIS_CONTACT_RTOL','2e-12'));initial_h=os.environ.get('APOPHIS_CONTACT_INITIAL_H','0')=='1'
    for iteration in range(maxiter):
        Y=z[:8*n].reshape(8,n,order='F');dur=np.exp(z[8*n:-1]);eta=z[-1]
        ends,P=rm.propagate(Y,dur[owner]*frac,u,A,c,beta,True,rtol=rtol)
        r=residual(s,Y,ends,eta,radius,initial_h)
        weights,columns=newton_scaling(Y,k,c)
        weights[8*n+1:]=1.;columns[-1]=1.
        norm=np.linalg.norm(weights*r)
        print('CONTACT_ITER',iteration,'Rc',radius,'eta',eta,'res',max(abs(r)),flush=True)
        current=dict(s,Y=Y,dur=dur,contact_multiplier=eta,contact_radius=radius,contact_newton_iterations=iteration,success=False)
        if checkpoint is not None:np.savez(checkpoint,**current)
        if max(abs(r))<tol:
            current['success']=True;return current,True
        J=jacobian(s,Y,ends,P,dur,eta,radius,initial_h)
        step=columns*splu(J.multiply(weights[:,None]).multiply(columns[None,:]).tocsc()).solve(-r*weights)
        alpha=min(1.,1/max(1.,max(abs(step[8*n:-1]))));fullalpha=alpha
        accepted=False
        for trial in range(16):
            zz=z+alpha*step;yy=zz[:8*n].reshape(8,n,order='F');dd=np.exp(zz[8*n:-1]);ee_eta=zz[-1]
            if min(yy[0])>0 and min(1+yy[1])>0 and min(yy[3])>0 and ee_eta>=-1e-8:
                try:
                    ee,_=rm.propagate(yy,dd[owner]*frac,u,A,c,beta,rtol=rtol)
                    rr=residual(s,yy,ee,ee_eta,radius,initial_h)
                    if np.linalg.norm(weights*rr)<norm*(1-1e-4*alpha):accepted=True;break
                except (RuntimeError,ValueError,FloatingPointError):pass
            alpha*=.5
        if alpha<.25 and max(abs(r))<.1 and os.environ.get('APOPHIS_CONTACT_WATCHDOG','0')=='1':
            probe=z+fullalpha*step
            for correction in range(8):
                yy=probe[:8*n].reshape(8,n,order='F');dd=np.exp(probe[8*n:-1]);ee_eta=probe[-1]
                if min(yy[0])<=0 or min(1+yy[1])<=0 or min(yy[3])<=0 or ee_eta<0:break
                try:
                    ee,pp=rm.propagate(yy,dd[owner]*frac,u,A,c,beta,True,rtol=rtol)
                    rr=residual(s,yy,ee,ee_eta,radius,initial_h);merit=np.linalg.norm(weights*rr)
                    if merit<.5*norm or max(abs(rr))<tol:
                        zz=probe;accepted=True;alpha=1.;print('CONTACT_WATCHDOG_ACCEPTED',correction+1,merit/norm,flush=True);break
                    if merit>10000*norm:break
                    jj=jacobian(s,yy,ee,pp,dd,ee_eta,radius,initial_h)
                    v=columns*splu(jj.multiply(weights[:,None]).multiply(columns[None,:]).tocsc()).solve(-weights*rr)
                    scale=min(1.,1/max(1.,max(abs(v[8*n:-1]))))
                    probe=probe+scale*v
                except (RuntimeError,ValueError,FloatingPointError):break
        print('CONTACT_ALPHA',alpha,accepted,flush=True)
        if not accepted:
            if max(abs(r))<1e-4 and rtol>2e-14:
                rtol=max(2e-14,rtol*.1);slow=0;print('REFINE_CONTACT_INTEGRATION',rtol,flush=True);continue
            return current,False
        slow=slow+1 if alpha<.01 else 0
        if slow>=3:
            if max(abs(r))<1e-4 and rtol>2e-14:
                rtol=max(2e-14,rtol*.1);slow=0;print('REFINE_CONTACT_INTEGRATION',rtol,flush=True);continue
            return current,False
        z=zz
    return current,False
