"""Dense evaluation of batched exact canonical shooting segments."""
from rotating_ms import *
class ExactTrajectory:
 def __init__(self,s):
  self.Y=s['Y'];self.n=self.Y.shape[1];self.A=float(s['A']);self.c=float(s['c']);self.beta=float(s['beta']);self.mode=s['modes'];self.h=s['dur'][s['owner']]*s['frac'];self.grid=np.r_[0,np.cumsum(self.h)]
  def rhs(t,z):return (dynamics(z.reshape(8,self.n),self.A,self.c,self.mode,self.beta)*self.h).ravel()
  self.sol=solve_ivp(rhs,[0,1],self.Y.ravel(),method='DOP853',rtol=2e-12,atol=2e-14,dense_output=True)
  if not self.sol.success:raise RuntimeError(self.sol.message)
 def __call__(self,theta):
  theta=np.atleast_1d(theta);seg=np.clip(np.searchsorted(self.grid,theta,side='right')-1,0,self.n-1);tau=(theta-self.grid[seg])/self.h[seg];pan=np.clip(np.searchsorted(self.sol.sol.ts,tau,side='right')-1,0,len(self.sol.sol.interpolants)-1);out=np.empty((8,len(theta)))
  for k in np.unique(pan):
   ix=np.where(pan==k)[0];jj=seg[ix];iv=self.sol.sol.interpolants[k];x=(tau[ix]-iv.t_old)/iv.h;v=np.zeros((8,len(ix)))
   for j,f in enumerate(reversed(iv.F)):
    v+=f.reshape(8,self.n)[:,jj];v*=x if j%2==0 else 1-x
   out[:,ix]=v+iv.y_old.reshape(8,self.n)[:,jj]
  return out

 def segment(self,index,tau):
  """Evaluate one segment at its local coordinate, retaining its endpoint side."""
  pan=int(np.clip(np.searchsorted(self.sol.sol.ts,tau,side='right')-1,0,len(self.sol.sol.interpolants)-1))
  iv=self.sol.sol.interpolants[pan];x=(tau-iv.t_old)/iv.h;v=np.zeros(8)
  for j,f in enumerate(reversed(iv.F)):
   v+=f.reshape(8,self.n)[:,index];v*=x if j%2==0 else 1-x
  return v+iv.y_old.reshape(8,self.n)[:,index]
