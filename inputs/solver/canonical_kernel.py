"""One compiled canonical kernel with physical parameters as runtime inputs."""
from functools import lru_cache
import casadi as ca
@lru_cache(1)
def kernel():
 y=ca.SX.sym('y',8);u=ca.SX.sym('u');par=ca.SX.sym('par',3);A,c,beta=ca.vertsplit(par);p,a,b,m,lp,la,lb,lm=ca.vertsplit(y);W=1+a
 pv=ca.sqrt(p)*lb;pw=2*p**1.5/W*lp+2*ca.sqrt(p)*la+ca.sqrt(p)*b/W*lb
 S=-ca.sqrt(pv*pv+pw*pw)/m-lm/c;K=-b*la+a*lb+p**1.5/W**2*(beta+A*u*S);d=ca.gradient(K,y);f=ca.vertcat(d[4:],-d[:4])
 return ca.Function('canonicalCompiled',[y,u,par],[f,ca.jacobian(f,y),ca.jacobian(f,u)],{'jit':True,'compiler':'shell','jit_options':{'flags':'-O3'},'cse':True})
@lru_cache(16)
def mapped_kernel(n):return kernel().map(n)
@lru_cache(1)
def rhs_kernel():
 y=ca.SX.sym('y',8);u=ca.SX.sym('u');par=ca.SX.sym('par',3);f=kernel()(y,u,par)[0]
 return ca.Function('canonicalRhsCompiled',[y,u,par],[f],{'jit':True,'compiler':'shell','jit_options':{'flags':'-O3'},'cse':True})
@lru_cache(16)
def mapped_rhs(n):return rhs_kernel().map(n)
