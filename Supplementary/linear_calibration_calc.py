from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares

BACKGROUND_DEGREE=4
SPECTRAL_POINTS=2001
WIDTH_FRACTION=0.08
BROADENING_FRACTION=0.002

def absorption_spectrum(energy,ground_column,omega,eta):
 energy=np.asarray(energy,float)-float(energy[0])
 weights=np.abs(np.asarray(ground_column)[1:])**2
 return (eta/np.pi/((np.asarray(omega)[:,None]-energy[None,1:])**2+eta**2))@weights

def simulated_peak_scan(energy,ground_column,target_gap):
 center=float(f'{target_gap:.3g}')
 halfwidth=WIDTH_FRACTION*center
 eta=BROADENING_FRACTION*center
 omega=np.linspace(center-halfwidth,center+halfwidth,SPECTRAL_POINTS)
 return dict(omega=omega,spectrum=absorption_spectrum(energy,ground_column,omega,eta),eta=np.array(eta))

def fit_peak(omega,spectrum,eta,degree=BACKGROUND_DEGREE):
 omega=np.asarray(omega,float);spectrum=np.asarray(spectrum,float);eta=float(eta)
 if omega.ndim!=1 or spectrum.shape!=omega.shape or not np.all(np.isfinite(spectrum)):
  raise ValueError('Invalid sampled spectrum')
 center=float(omega[np.argmax(spectrum)])
 halfwidth=(omega[-1]-omega[0])/2
 scale=float(np.max(np.abs(spectrum)))
 if scale<=0:raise ValueError('Empty spectrum')
 u=(omega-center)/eta;v=(omega-center)/halfwidth;y=spectrum/scale
 polynomial=np.column_stack([v**p for p in range(degree+1)])
 def model(p):return p[0]/(1+(u-p[1])**2)+polynomial@p[2:]
 def jac(p):
  q=u-p[1];den=1+q*q
  return np.column_stack([1/den,2*p[0]*q/den**2,polynomial])
 p0=np.r_[max(float(y.max()-np.median(y)),1e-5),0,np.zeros(degree+1)]
 p0[2]=np.median(y)
 lower=np.r_[0,-halfwidth/(2*eta),np.full(degree+1,-np.inf)]
 upper=np.r_[np.inf,halfwidth/(2*eta),np.full(degree+1,np.inf)]
 fit=least_squares(lambda p:model(p)-y,p0,jac=jac,bounds=(lower,upper),xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=1000)
 if not fit.success:raise RuntimeError(fit.message)
 weight=float(fit.x[0]*scale*np.pi*eta)
 return dict(gap=float(center+fit.x[1]*eta),weight=weight,amplitude=float(np.sqrt(weight)),relative_rms=float(np.linalg.norm(model(fit.x)-y)/np.linalg.norm(y)),fit_cost=float(fit.cost),evaluations=int(fit.nfev),eta=eta,background_degree=degree)

def signed_ground_amplitudes(scans):
 # Four independently sampled linear spectra; no matrix element is accepted.
 fitted={key:fit_peak(**value) for key,value in scans.items()}
 product=(fitted['plus']['weight']-fitted['minus']['weight'])/4
 first=fitted['first']['amplitude']
 second=np.sign(product)*fitted['second']['amplitude']
 return first,second,dict(fits=fitted,cross_weight=float(product),cross_consistency=float(product-first*second))

def save_scan(path,scan):np.savez_compressed(path,**scan)

def calibrate_mixed_model(model):
 """Simulate linear measurements, then calibrate only from sampled spectra.

 The model is used by the spectrum simulator. The fit and sign-recovery
 interfaces accept sampled spectra only; no excited-to-excited link enters.
 The phase convention makes the fitted Q-prime ground amplitude positive.
 """
 meta=model.get('metadata')
 if meta is None:meta=json.loads(str(model['metadata_json']))
 E=np.asarray(model['energy']);z=model['O_sigma'];q=model['O_epsilon'];a=model['O_aux'];idx=meta['indices']
 scans={}
 def measured(name,op,gap):
  scan=simulated_peak_scan(E,op[:,0],gap);scans[name]=scan
  return fit_peak(**scan)
 fs=measured('sigma',z,E[idx['sigma']]);fe=measured('epsilon',q,E[idx['epsilon']])
 beta_scans={name:simulated_peak_scan(E,op[:,0],E[idx['sigma']]) for name,op in [('first',z),('second',a),('plus',z+a),('minus',z-a)]}
 mz,ma,beta_audit=signed_ground_amplitudes(beta_scans);beta=ma/mz
 qp=beta*z-a
 fp=measured('prime_readout',qp,E[idx['sigma_prime']])
 sign_scans={name:simulated_peak_scan(E,op[:,0],E[idx['sigma_prime']]) for name,op in [('first',qp),('second',z),('plus',qp+z),('minus',qp-z)]}
 _,mzprime,sign_audit=signed_ground_amplitudes(sign_scans)
 return dict(beta=float(beta),M_readout_bare_signed=float(mzprime),
  primary=dict(gap_intermediate=fs['gap'],gap_output=fe['gap'],M_first=fs['amplitude'],M_middle=fs['amplitude'],M_readout=fe['amplitude']),
  epsilon_first=dict(gap_intermediate=fe['gap'],gap_output=fp['gap'],M_first=fe['amplitude'],M_middle=fs['amplitude'],M_readout=fp['amplitude']),
  sigma_first=dict(gap_intermediate=fs['gap'],gap_output=fp['gap'],M_first=fs['amplitude'],M_middle=fe['amplitude'],M_readout=fp['amplitude']),
  fits=dict(sigma=fs,epsilon=fe,prime_readout=fp),
  sign_audit=dict(beta=beta_audit,prime=sign_audit))
