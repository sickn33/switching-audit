"""Canonical Kepler coast map with controlled quadrature of the time cost.

The state map is an exact rotation in (a,b). The costate map is the
cotangent lift minus the gradient of beta*elapsed_time. Quadrature order
is checked against a doubled rule; no coast or costate dynamics are omitted.
"""
from functools import lru_cache
import casadi as ca
import numpy as np
from numpy.polynomial.legendre import leggauss

@lru_cache(8)
def kernel(degree):
    y=ca.SX.sym('coast_y',8);h=ca.SX.sym('coast_h');beta=ca.SX.sym('coast_beta')
    p,a,b,m=ca.vertsplit(y[:4]);nodes,weights=leggauss(degree)
    tau=0
    for node,weight in zip(nodes,weights):
        angle=h*(node+1)/2
        tau+=weight*h/2*p**1.5/(1+a*ca.cos(angle)-b*ca.sin(angle))**2
    C=ca.cos(h);S=ca.sin(h)
    state=ca.vertcat(p,C*a-S*b,S*a+C*b,m)
    gradient=ca.gradient(tau,y[:4]);initial=y[4:]-beta*gradient
    costate=ca.vertcat(initial[0],C*initial[1]-S*initial[2],S*initial[1]+C*initial[2],initial[3])
    out=ca.vertcat(state,costate)
    return ca.Function('keplerCoast',[y,h,beta],[out,ca.jacobian(out,y),ca.jacobian(out,beta)],{'jit':True,'compiler':'shell','jit_options':{'flags':'-O3'},'cse':True})

@lru_cache(64)
def mapped(degree,n):return kernel(degree).map(n)

def coast_map(Y,h,beta,stm=True):
    n=Y.shape[1];h=np.asarray(h)
    if np.any(Y[0]<=0) or np.any(h<0):raise ValueError('Invalid coast state or duration')
    phase=np.arctan2(Y[2],Y[1]);minimum_angle=np.mod(np.pi-phase,2*np.pi)
    minimum_W=np.minimum(1+Y[1],1+Y[1]*np.cos(h)-Y[2]*np.sin(h))
    minimum_W=np.where(minimum_angle<=h,1-np.hypot(Y[1],Y[2]),minimum_W)
    if np.any(minimum_W<=0):raise ValueError('Coast crosses a nonpositive angular-speed denominator')
    previous=None
    for degree in (16,32,64,128):
        raw=mapped(degree,n)(Y,h.reshape(1,-1),beta)
        result=(np.asarray(raw[0]),np.asarray(raw[1]).reshape(8,n,8).transpose(0,2,1),np.asarray(raw[2]))
        if previous is not None:
            error=max(float(np.max(abs(a-b)/(1+abs(a)))) for a,b in zip(result,previous))
            if error<2e-13:return result[0],result[1] if stm else None,result[2] if stm else None
        previous=result
    raise RuntimeError('Coast-map quadrature did not meet its error criterion')
