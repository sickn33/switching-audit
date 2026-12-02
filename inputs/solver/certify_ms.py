"""Numerical continuous-arc PMP certificate, including extrema between samples."""
from exact_trajectory import *
from pathlib import Path
from scipy.io import savemat
from numpy.polynomial.legendre import leggauss
import argparse
import json
from problem_spec import load_problem

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("candidate", type=Path)
parser.add_argument("--problem", type=Path, help="Independent problem JSON (required for new candidates)")
args = parser.parse_args()
candidate = OUT / args.candidate
problem, problem_hash = load_problem(candidate, args.problem)
V0 = np.sqrt(398600.44/6578.137)
t0 = 6578.137/V0
wet_expected = problem["wet_kg"]
dry_expected = problem["dry_kg"]
required_c3 = problem["target_vinf_km_s"]**2
s=np.load(candidate);s={k:s[k] for k in s.files};Y=s['Y'];dur=s['dur'];mode=s['modes'];owner=s['owner'];frac=s['frac'];A=float(s['A']);c=float(s['c']);R=float(s['R']);beta=float(s['beta']);Etarget=float(s.get('Etarget',required_c3/V0**2));m0=float(s.get('m0',wet_expected));dry=float(s.get('dry',dry_expected))
tr=ExactTrajectory(s);n=tr.n;h=tr.h;ns=max(17,int(np.ceil(max(h)/.1))+1);nodes=np.linspace(0,1,ns);ys=tr.sol.sol(nodes).reshape(8,n,ns);end=ys[:,:,-1];flat=ys.reshape(8,-1);p,a,b,m,lp,la,lb,lm=flat;S=switching(flat,c);u=np.repeat(mode,ns);D=p**1.5/(1+a)**2;H=(-b*la+a*lb)/D+beta+A*u*S;r=p/(1+a);v=b/np.sqrt(p);sw=np.where(np.diff(owner)!=0)[0];res=residual(Y,end,A,c,R,beta,sw,Etarget,mode[-1]);violation=np.where(u>.5,np.maximum(S,0),np.maximum(-S,0));Rmin=6378.137/6578.137
# An isolated state-bound contact is not a throttle switch.
contact_checks={}
if 'contact_after_segment' in s:
 from soi_contact_ms import residual as contact_residual,contact_kernel
 ci=int(s['contact_after_segment']);eta=float(s['contact_multiplier']);Rc=float(s['contact_radius'])
 sw=np.flatnonzero(np.diff(mode)!=0)
 res=contact_residual(s,Y,end,eta,Rc)
 jm=np.asarray(contact_kernel(Rc)(end[:,ci],eta)[0]).ravel()
 before=end[:,ci];after=Y[:,ci+1]
 def polar_lambda(z):
  p,a,b,m,lp,la,lb,lm=z;rr=p/(1+a);vv=b/np.sqrt(p);ww=(1+a)/np.sqrt(p)
  return np.array([2*rr*ww**2*lp+ww**2*la+vv*ww*lb,np.sqrt(p)*lb,2*p**1.5/(1+a)*lp+2*np.sqrt(p)*la+np.sqrt(p)*b/(1+a)*lb,lm])
 jump_error=float(np.max(abs(polar_lambda(after)-polar_lambda(before)-np.array([-eta/Rc,0,0,0]))))
 contact_checks=dict(state_constraint_contact=True,contact_multiplier=eta,contact_radius_error_nd=abs(Rc-R),contact_tangency_error_nd=abs(before[2]/np.sqrt(before[0])),contact_radial_costate_jump_error=jump_error,contact_same_coast=bool(mode[ci]==mode[ci+1]==0),contact_same_control=bool(mode[ci]==mode[ci+1] and mode[ci] in (0.,1.)),contact_control=float(mode[ci]))
 contact_checks['state_constraint_contact_passed']=bool(eta>=0 and abs(Rc-R)<1e-10 and contact_checks['contact_tangency_error_nd']<1e-8 and jump_error<1e-8 and contact_checks['contact_same_control'])
# Refine radial and switching extrema; sampling only supplies root brackets.
y=ca.SX.sym('y',8);uu=ca.SX.sym('u');p,a,b,m,lp,la,lb,lm=ca.vertsplit(y);pv=ca.sqrt(p)*lb;pw=2*p**1.5/(1+a)*lp+2*ca.sqrt(p)*la+ca.sqrt(p)*b/(1+a)*lb;ss=-ca.sqrt(pv*pv+pw*pw)/m-lm/c;ff,_=build(A,c,beta)(y,uu);rate=ca.Function('switchRate',[y,uu],[ca.jacobian(ss,y)@ff]);rates=np.array(rate.map(n*ns)(flat,u.reshape(1,-1))).reshape(n,ns)
radial_extrema=[];switch_extrema=[];sign_max=float(violation.max())
for i in range(n):
 for j in np.where(ys[2,i,:-1]*ys[2,i,1:]<0)[0]:
  root=brentq(lambda tau:tr.segment(i,tau)[2],nodes[j],nodes[j+1],xtol=1e-12);z=tr.segment(i,root);radial_extrema.append(float(z[0]/(1+z[1])))
 for j in np.where(rates[i,:-1]*rates[i,1:]<0)[0]:
  root=brentq(lambda tau:float(rate(tr.segment(i,tau),float(mode[i]))),nodes[j],nodes[j+1],xtol=1e-12);sv=float(switching(tr.segment(i,root)[:,None],c)[0]);switch_extrema.append(sv);sign_max=max(sign_max,sv if mode[i]>.5 else -sv)
# Independent physical-time quadrature and mass-flow identity.
gq,wq=leggauss(16);q=(gq+1)/2;wq=wq/2;zq=tr.sol.sol(q).reshape(8,n,16);Dq=zq[0]**1.5/(1+zq[1])**2;times=h*(Dq@wq);tf=times.sum();burntime=np.dot(times,mode);mass_identity=abs((1-end[3,-1])-A/c*burntime)*m0
allr=np.r_[r,radial_extrema];last=end[:,-1];rf=last[0]/(1+last[1]);C3=(last[1]**2+last[2]**2-1)/last[0]*V0**2;primer=np.hypot(np.sqrt(flat[0])*flat[6],2*flat[0]**1.5/(1+flat[1])*flat[4]+2*np.sqrt(flat[0])*flat[5]+np.sqrt(flat[0])*flat[2]/(1+flat[1])*flat[6])
checks={'samples_per_segment':ns,'target_error_km2_s2':abs(Etarget*V0**2-required_c3),'solver_success':bool(s['success']),'integration_success':bool(tr.sol.success),'boundary_continuity_max':float(np.max(abs(res))),'switch_max':float(np.max(abs(switching(end[:,sw],c)))) if len(sw) else 0.,'sign_violation_max':float(sign_max),'switch_extrema_checked':len(switch_extrema),'radial_extrema_checked':len(radial_extrema),'H_scaled_max':float(np.max(abs(H))/(A/c)),'minimum_radius_nd':float(allr.min()),'maximum_radius_nd':float(allr.max()),'minimum_mass_fraction':float(flat[3].min()),'minimum_W':float((1+flat[1]).min()),'minimum_burn_primer':float(primer[u>.5].min()),'final_radial_velocity_nd':float(last[2]/np.sqrt(last[0])),'minimum_arc_longitude':float(dur.min()),'binary_throttle_error':float(np.max(np.minimum(abs(mode),abs(mode-1)))),'final_radius_error_km':float((rf-R)*6578.137),'final_C3_km2_s2':float(C3),'target_C3_km2_s2':required_c3,'flight_days_candidate':float(tf*t0/86400),'fuel_kg_candidate':float(m0*(1-last[3])),'mixed_cost_kg_candidate':float(m0*(1-last[3]+beta*tf)),'mass_time_consistency_kg':float(mass_identity),'native_MATLAB_verified':False,'accepted_for_campaign':False}
expected = np.array([problem["thrust_N"]*t0/(1000*wet_expected*V0), problem["isp_s"]*9.80665/(1000*V0),
                     problem["time_penalty_kg_per_day"]*t0/(86400*wet_expected), wet_expected, dry_expected,
                     problem["soi_radius_km"]/6578.137])
actual = np.array([A,c,beta,m0,dry,R])
parameter_error = float(np.max(np.abs(actual-expected)/np.maximum(np.abs(expected),1e-30)))
declared_vinf_ok = "target_vinf" not in s or abs(float(s["target_vinf"])-problem["target_vinf_km_s"])<=1e-10
identity_ok = ("engine" not in s or str(s["engine"])==problem["engine"]) and ("N" not in s or float(s["N"])==problem["count"])
checks.update(problem_sha256=problem_hash, problem_case=problem["case_id"], case_engine=problem["engine"],
              case_count=problem["count"], declared_vinf_matches=bool(declared_vinf_ok),
              missing_optional_metadata=[k for k in ("engine","N","m0","dry","target_vinf","Etarget") if k not in s],
              achieved_c3_error_km2_s2=abs(float(C3)-required_c3),
              parameters_error_max_relative=parameter_error,
              parameters_match_campaign=bool(identity_ok and parameter_error<1e-10 and float(s.get("parameter",1))>=1-1e-12))
checks.update(first_SOI_exit_passed=bool(allr.max()<=R+1e-7),SOI_overshoot_km=float(max(0,allr.max()-R)*6578.137))
checks['numerical_PMP_checks_passed']=bool(checks['declared_vinf_matches'] and checks['achieved_c3_error_km2_s2']<=1e-6 and checks['target_error_km2_s2']<=1e-10 and checks['parameters_match_campaign'] and checks['solver_success'] and checks['integration_success'] and checks['minimum_burn_primer']>1e-10 and checks['binary_throttle_error']<1e-12 and checks['boundary_continuity_max']<=1e-8 and checks['sign_violation_max']<=1e-6 and checks['switch_max']<=1e-8 and checks['H_scaled_max']<=1e-6 and allr.min()>=Rmin-1e-9 and allr.max()<=R+1e-7 and flat[3].min()>=dry/m0-1e-10 and checks['final_radial_velocity_nd']>0 and dur.min()>0 and checks['minimum_W']>0 and mass_identity<1e-4)
checks.update(contact_checks)
if contact_checks:checks['numerical_PMP_checks_passed']=bool(checks['numerical_PMP_checks_passed'] and contact_checks['state_constraint_contact_passed'])
name=candidate.stem;(OUT/(name+'_certificate.json')).write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2));savemat(OUT/(name+'_native.mat'),dict(Y=Y,h=h,mode=mode,expected=end,A=A,c=c,beta=beta,R=R,**({k:s[k] for k in ('contact_after_segment','contact_multiplier','contact_radius')} if contact_checks else {})));np.savez(OUT/(name+'_times.npz'),segment_time_nd=times,flight_time_nd=tf)
