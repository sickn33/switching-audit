"""Secant-predicted amplitude continuation from an accepted family point."""
from rotating_ms import *
from pathlib import Path
from orbit_continue import prune
OUT.mkdir(parents=True,exist_ok=True)
q=np.load(sys.argv[1]);s={k:q[k] for k in q.files};h=float(s['homotopy']);step=float(os.environ.get('APOPHIS_AMPLITUDE_INITIAL_STEP','.005'));minimum_step=float(os.environ.get('APOPHIS_AMPLITUDE_MIN_STEP','1e-4'));previous=None;failures=0
for iteration in range(500):
 last_pruned,changed=prune(s) if min(s['dur'])<.01 else (s,False)
 if changed:
  s=last_pruned;h=float(s['homotopy']);previous=None;step=.005
  np.savez(OUT/'arc_homotopy_latest.tmp.npz',**s);(OUT/'arc_homotopy_latest.tmp.npz').replace(OUT/'arc_homotopy_latest.npz')
  print('AMPLITUDE_TOPOLOGY_CORRECTED',h,len(s['dur']),flush=True)
  if h==1 and np.array_equal(s['uold'],s['unew']):
   s.update(success=True);np.savez(OUT/'bang_endpoint.npz',**s);print('BINARY_ENDPOINT_REQUIRES_CERTIFICATE',flush=True);break
 if step<minimum_step:print('AMPLITUDE_FOLD',h,flush=True);break
 target=h+np.sign(1-h)*min(abs(1-h),step);candidate=dict(s);Y=s['Y'].copy();dur=s['dur'].copy()
 if previous is not None:
  ratio=(target-h)/(h-float(previous['homotopy']));Y+=ratio*(s['Y']-previous['Y']);dur+=ratio*(s['dur']-previous['dur'])
  if min(dur)<=0:step*=.5;continue
 elif 'tanY' in s and abs(float(s.get('tanh',0)))>1e-12:
  delta=(target-h)/float(s['tanh']);Y+=delta*s['tanY'];dur+=delta*s['tandur']
  if min(dur)<=0:step*=.5;continue
 modes=((1-target)*s['uold']+target*s['unew'])[s['owner']]
 print('PREDICTED_AMPLITUDE',target,flush=True)
 yy,dd,ok=solve_ms(Y,dur,modes,*[float(s[k]) for k in ['A','c','R','beta']],s['owner'],s['frac'],maxiter=25,Etarget=float(s.get('Etarget',0)))
 if ok:
  failures=0;previous=s;s=dict(s);s.update(Y=yy,dur=dd,modes=modes,homotopy=target,success=True);h=target;step=min(.1,step*1.5)
  np.savez(OUT/'arc_homotopy_latest.tmp.npz',**s);(OUT/'arc_homotopy_latest.tmp.npz').replace(OUT/'arc_homotopy_latest.npz')
  print('AMPLITUDE_ACCEPTED',h,flush=True)
  if h==1:
   np.savez(OUT/'bang_endpoint.npz',**s);print('BINARY_ENDPOINT_REQUIRES_CERTIFICATE',flush=True);break
 else:
  step*=.5;failures+=1
  if step<minimum_step or failures>=6:print('AMPLITUDE_FOLD',h,flush=True);break
