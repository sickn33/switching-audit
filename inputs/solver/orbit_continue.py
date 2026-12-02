"""Continue the exact PMP family by inserting complete initial burn revolutions."""
from exact_trajectory import *
from angle_ms import solve_angle,ANGLE_TANGENT

def add_orbits(s,count):
 from types import SimpleNamespace
 lengths0=s['dur'][s['owner']]*s['frac']
 tr=SimpleNamespace(h=lengths0,grid=np.r_[0,np.cumsum(lengths0)])
 h=float(s['homotopy']);A,c,R,beta=[float(s[k]) for k in ['A','c','R','beta']]
 assert s['uold'][0]==1 and s['unew'][0]==1
 cut=int(np.flatnonzero(s['owner']!=0)[0])
 early=os.environ.get('APOPHIS_ORBIT_EARLY','0')=='1'
 insert=min(cut-1,int(np.searchsorted(tr.grid,16*np.pi))) if early else cut
 initial=s['Y'][:,insert] if early else propagate(s['Y'][:,cut-1:cut],tr.h[cut-1:cut],np.ones(1),A,c,beta,False)[0][:,0]
 span=2*np.pi*count;k=max(1,int(np.ceil(span/.4)));grid=np.linspace(0,span,k+1)
 def rhs(t,y):return dynamics(y[:,None],A,c,np.array([1.]),beta)[:,0]
 extra=solve_ivp(rhs,[0,span],initial,method='DOP853',rtol=2e-12,atol=2e-14,t_eval=grid)
 if not extra.success:return s,False
 Y=np.column_stack([s['Y'][:,:insert],extra.y[:,:-1],s['Y'][:,insert:]]);dur=s['dur'].copy();dur[0]+=span;owner=np.r_[s['owner'][:insert],np.zeros(k,dtype=int),s['owner'][insert:]];lengths=np.r_[tr.h[:insert],np.repeat(span/k,k),tr.h[insert:]];frac=lengths/dur[owner]
 print('ORBIT_STEP',count,'h',h,'target_angle',dur.sum(),'nodes',Y.shape[1],flush=True)
 yy,dd,hh,ok=solve_angle(Y,dur,h,dur.sum(),A,c,R,beta,owner,frac,s['uold'],s['unew'],maxiter=25,Etarget=float(s.get('Etarget',0)))
 if not ok:return s,False
 result={k:v for k,v in s.items() if k not in ['prevY','prevdur','prevh','tanY','tandur','tanh','newton_iterations']}
 result.update(Y=yy,dur=dd,owner=owner,frac=frac,homotopy=hh,modes=((1-hh)*s['uold']+hh*s['unew'])[owner],success=True,nextangle=.3,**ANGLE_TANGENT)
 return result,True

def prune_vanishing(s):
 d=s['dur'];j=int(np.argmin(d))
 if len(d)<2 or d[j]>=1e-7:return s,False
 keep=s['owner']!=j;oldowner=s['owner'][keep];reducedowner=oldowner-(oldowner>j)
 reduced=np.delete(d,j);labels=np.column_stack([np.delete(s['uold'],j),np.delete(s['unew'],j)])
 groups=[];mapping=[]
 for i,label in enumerate(labels):
  if not groups or not np.array_equal(label,labels[groups[-1][-1]]):groups.append([i])
  else:groups[-1].append(i)
  mapping.append(len(groups)-1)
 no=labels[[g[0] for g in groups],0];nn=labels[[g[0] for g in groups],1]
 dd=np.array([sum(reduced[g]) for g in groups]);owner=np.array(mapping)[reducedowner]
 frac=d[oldowner]*s['frac'][keep]/dd[owner];Y=s['Y'][:,keep]
 print('REMOVE_ZERO_WIDTH_ARC',j,float(d[j]),flush=True)
 try:
  if np.array_equal(no,nn):
   Y,dd,ok=solve_ms(Y,dd,nn[owner],*[float(s[k]) for k in ['A','c','R','beta']],owner,frac,maxiter=25,Etarget=float(s.get('Etarget',0)));h=1.;ANGLE_TANGENT.clear()
  else:Y,dd,h,ok=solve_angle(Y,dd,float(s['homotopy']),sum(dd),*[float(s[k]) for k in ['A','c','R','beta']],owner,frac,no,nn,maxiter=20,Etarget=float(s.get('Etarget',0)))
 except (RuntimeError,ValueError,FloatingPointError) as exc:print('ZERO_ARC_CORRECTION_REJECTED',str(exc),flush=True);return s,False
 if not ok:return s,False
 result={k:v for k,v in s.items() if k not in ['prevY','prevdur','prevh','tanY','tandur','tanh','newton_iterations']}
 result.update(Y=Y,dur=dd,owner=owner,frac=frac,uold=no,unew=nn,homotopy=h,modes=((1-h)*no+h*nn)[owner],**ANGLE_TANGENT)
 return result,True

def prune(s):
 if min(s['dur'])<1e-7:return prune_vanishing(s)
 d=s['dur'];old=s['uold'];new=s['unew'];candidates=[j for j in range(1,len(d)-1) if d[j]<.01 and old[j-1]==old[j+1] and new[j-1]==new[j+1] and (old[j]!=old[j-1] or new[j]!=new[j-1])]
 if not candidates:return s,False
 j=min(candidates,key=lambda j:d[j]);labels=np.column_stack([old,new]);labels[j]=labels[j-1];groups=[];mapping=[]
 for ii,label in enumerate(labels):
  if not groups or not np.array_equal(label,labels[groups[-1][-1]]):groups.append([ii])
  else:groups[-1].append(ii)
  mapping.append(len(groups)-1)
 no=labels[[g[0] for g in groups],0];nn=labels[[g[0] for g in groups],1];dd=np.array([sum(d[g]) for g in groups]);owner=np.array(mapping)[s['owner']];frac=d[s['owner']]*s['frac']/dd[owner]
 print('ORBIT_PRUNE',j,float(d[j]),flush=True)
 if np.array_equal(no,nn):
  Y,dd,ok=solve_ms(s['Y'].copy(),dd,nn[owner],*[float(s[k]) for k in ['A','c','R','beta']],owner,frac,maxiter=25,Etarget=float(s.get('Etarget',0)))
  h=1.;ANGLE_TANGENT.clear()
 else:
  try:Y,dd,h,ok=solve_angle(s['Y'].copy(),dd,float(s['homotopy']),d.sum(),*[float(s[k]) for k in ['A','c','R','beta']],owner,frac,no,nn,maxiter=20,Etarget=float(s.get('Etarget',0)))
  except RuntimeError as exc:print('PRUNE_REJECTED',str(exc),flush=True);return s,False
 if not ok:return s,False
 result={k:v for k,v in s.items() if k not in ['prevY','prevdur','prevh','tanY','tandur','tanh','newton_iterations']};result.update(Y=Y,dur=dd,owner=owner,frac=frac,uold=no,unew=nn,homotopy=h,modes=((1-h)*no+h*nn)[owner],**ANGLE_TANGENT)
 return result,True

def save(s):
 np.savez(OUT/'orbit_latest.tmp.npz',**s);(OUT/'orbit_latest.tmp.npz').replace(OUT/'orbit_latest.npz')

if __name__=='__main__':
 s=np.load(sys.argv[1]);s={k:s[k] for k in s.files};count=float(sys.argv[2]) if len(sys.argv)>2 else float(s.get('next_orbit_count',4.));rate=float(s.get('dh_per_orbit',0));cap=float(sys.argv[3]) if len(sys.argv)>3 else float(s.get('max_orbit_count',16));last_endpoint_attempt=-1.
 for iteration in range(150):
  h=float(s['homotopy'])
  if .85<h<1:
   save(s);print('ORBIT_NEEDS_LOCAL_ENDPOINT_APPROACH',h,flush=True);break
  if h>=1 or (h>.99 and h-last_endpoint_attempt>.005):
   last_endpoint_attempt=h;print('TRY_BINARY_ENDPOINT',h,flush=True)
   Y,dur,ok=solve_ms(s['Y'].copy(),s['dur'].copy(),s['unew'][s['owner']],*[float(s[k]) for k in ['A','c','R','beta']],s['owner'],s['frac'],maxiter=25,Etarget=float(s.get('Etarget',0)))
   if ok:
    s.update(Y=Y,dur=dur,modes=s['unew'][s['owner']],homotopy=1.,success=True);np.savez(OUT/'bang_endpoint.npz',**s);print('BINARY_ENDPOINT_EQUATIONS_CONVERGED',flush=True);break
  s,pruned=prune(s)
  if pruned:save(s);continue
  h=float(s['homotopy'])
  if rate>0:count=min(count,max(.125,(1.02-h)/rate))
  try:result,ok=add_orbits(s,count)
  except (RuntimeError,ValueError,FloatingPointError) as error:print('ORBIT_TRIAL_REJECTED',str(error),flush=True);ok=False
  if ok:
   rate=(float(result['homotopy'])-h)/count;s=result;s['dh_per_orbit']=rate;s['last_orbit_count']=count;count=min(cap,count*(2 if int(s.get('newton_iterations',20))<=10 else 1));s['next_orbit_count']=count;s['max_orbit_count']=cap;save(s);print('ORBIT_ACCEPTED',s['homotopy'],'angle',s['dur'].sum(),'dh_per_orbit',rate,flush=True)
  else:
   if count<=1:
    print('ORBIT_NEEDS_LOCAL_CONTINUATION',flush=True);break
   count*=.5;cap=min(cap,count)
