"""TCI calibration and cutoff checks, computed from Hamiltonians and sampled spectra.

No archived model or manuscript data are required. Analysis routines accept
sampled spectra and fitted vacuum calibrations; direct ratios are posterior audits.
"""
import json,time
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from mixed_model_calc import build_mixed_model,simulate_mixed_model,response_grid,canonical_laurent_fit
from linear_calibration_calc import calibrate_mixed_model
GAMMA=0.0001
SIGNS=np.array([[1.,-1.,1.,-1.],[1.,1.,-1.,-1.]])
WEIGHTS=np.array([1.,-1.,-1.,1.])/4
def absorption(energy,operator,frequency,gamma=GAMMA):
 energy=np.asarray(energy,float)-energy[0];w=abs(np.asarray(operator)[1:,0])**2
 result=np.zeros(len(frequency))
 for start in range(0,len(frequency),4096):
  sl=slice(start,start+4096)
  result[sl]=np.sum(w[None,:]*gamma/((frequency[sl,None]-energy[None,1:])**2+gamma**2),axis=1)
 return result

def discover_peaks(frequency,spectrum,n):
 indices,_=find_peaks(spectrum,prominence=max(spectrum)*1e-5,distance=8)
 if len(indices)<n:raise ValueError(f'Only {len(indices)} resolvable linear peaks; need {n}')
 return frequency[np.sort(indices)[:n]]

def fit_peak(frequency,spectrum,coarse_center,gamma=GAMMA,degree=4,fixed_center=None):
 frequency=np.asarray(frequency);y=np.asarray(spectrum);x=(frequency-coarse_center)/gamma
 scale=float(max(abs(y)));y=y/scale
 background=np.column_stack([(x/max(abs(x)))**k for k in range(degree+1)])
 def linear(shift):
  design=np.column_stack((1/(1+(x-shift)**2),background))
  coeff=np.linalg.lstsq(design,y,rcond=None)[0]
  return coeff,design@coeff-y
 if fixed_center is None:
  result=least_squares(lambda z:linear(z[0])[1],[0.],bounds=(-3.,3.),jac='3-point',xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=100)
  shift=float(result.x[0]);success=bool(result.success)
 else:shift=(fixed_center-coarse_center)/gamma;success=True
 coeff,res=linear(shift);weight=float(coeff[0]*scale*gamma)
 return {'gap':float(coarse_center+shift*gamma),'weight':weight,'amplitude':float(np.sqrt(max(0.,weight))),'relative_rms':float(np.sqrt(np.mean(res**2))),'success':success,'gamma':gamma,'background_degree':degree}

def sampled_peak(energy,operator,center,gamma=GAMMA):
 w=np.linspace(center-12*gamma,center+12*gamma,481)
 return w,absorption(energy,operator,w,gamma)

def calibrated_probe(model,centers,alpha,gamma=GAMMA):
 p=model['O_sigma']+alpha*model['O_aux'];e=model['energy'];fits={};raw={}
 for key,operator,center in [('sigma',p,centers['sigma']),('epsilon',model['O_epsilon'],centers['epsilon'])]:
  w,y=sampled_peak(e,operator,center,gamma);fits[key]=fit_peak(w,y,center,gamma);raw[key]=(w,y)
 return {'gap_sigma':fits['sigma']['gap'],'gap_epsilon':fits['epsilon']['gap'],'M_sigma':fits['sigma']['amplitude'],'M_epsilon':fits['epsilon']['amplitude'],'fits':fits,'alpha':float(alpha)},raw

def propagate(energy,spin,readout,calibration,*,cycles=384,ramp_cycles=6,area=.0025,steps=256,progress=False,sample_stride=16):
 keys={'gap_sigma','gap_epsilon','M_sigma','M_epsilon'}
 if set(calibration)!=keys:raise ValueError('Reference receives exactly four linear-spectrum values')
 e=np.asarray(energy,float);s=np.asarray(spin,complex);q=np.asarray(readout,complex)
 a,b,ms,me=[calibration[k] for k in ('gap_sigma','gap_epsilon','M_sigma','M_epsilon')]
 period=2*np.pi/b;dt=period/steps;ramp=ramp_cycles*period;measurement=cycles*period;total=ramp+measurement;amplitude=area/total
 nsteps=(ramp_cycles+cycles)*steps;first=ramp_cycles*steps
 state=np.zeros((3,len(e),4),complex);state[0,0]=1;reference=np.zeros((2,4),complex)
 locks=np.zeros((4,4),complex);norm_error=0.;second_norm=0.;start=time.time();traces=[]
 def rhs(t,state,reference):
  phase=np.exp(-1j*e*t);envelope=np.sin(np.pi*t/(2*ramp))**2 if t<ramp and ramp else 1.
  field=amplitude*envelope*(np.cos(a*t)*SIGNS[0]+np.cos((b-a)*t)*SIGNS[1])
  multiplier=-1j*phase.conj()[:,None]*field
  result=np.empty_like(state)
  batched=s@(phase[:,None]*np.concatenate((state[0],state[1]),axis=1))
  result[0]=multiplier*batched[:,:4];result[1]=multiplier*s[:,0,None];result[2]=multiplier*batched[:,4:]
  ref=np.empty_like(reference);ref[0]=-1j*ms*field*np.exp(1j*a*t);ref[1]=-1j*ms*field*np.exp(1j*(b-a)*t)*reference[0]
  return result,ref
 for i in range(nsteps+1):
  t=i*dt
  if i>=first:
   phase=np.exp(-1j*e*t);full,one,two=phase[:,None]*state
   lock=np.exp(-1j*b*t)
   full_q=np.sum(full.conj()*(q@full),axis=0).real
   cross=2*(q[0]@two).real;firstq=np.sum(one.conj()*(q@one),axis=0).real
   refq=2*me*(reference[1]*lock).real
   values=np.stack((full_q,cross,firstq,refq));weight=.5 if i in (first,nsteps) else 1.
   locks+=weight*lock*values
   if (i-first)%sample_stride==0 or i==nsteps:traces.append(np.r_[t,(values@WEIGHTS)])
  if i==nsteps:break
  k1,r1=rhs(t,state,reference);k2,r2=rhs(t+dt/2,state+dt*k1/2,reference+dt*r1/2);k3,r3=rhs(t+dt/2,state+dt*k2/2,reference+dt*r2/2);k4,r4=rhs(t+dt,state+dt*k3,reference+dt*r3)
  state+=dt*(k1+2*k2+2*k3+k4)/6;reference+=dt*(r1+2*r2+2*r3+r4)/6
  norm_error=max(norm_error,float(max(abs(np.sum(abs(state[0])**2,axis=0)-1))))
  second_norm=max(second_norm,float(max(abs(2*state[2,0].real+np.sum(abs(state[1])**2,axis=0)))))
  if progress and (i+1)%(steps*32)==0:print('PULSE',i+1,'/',nsteps,'seconds',round(time.time()-start,1),flush=True)
 if norm_error>1e-7 or second_norm>1e-9:raise ValueError(f'Pulse norm failure {norm_error} {second_norm}')
 signals=2*dt/measurement*(locks@WEIGHTS)
 return signals,dict(dt=dt,T_ramp=ramp,T_measure=measurement,T_total=total,lambda_value=amplitude,actual_envelope_area=amplitude*(measurement+ramp/2),max_norm_error=norm_error,max_second_order_norm_error=second_norm,seconds=time.time()-start,renormalized=False),np.array(traces)









def metadata(model):
 return model['metadata'] if 'metadata' in model else json.loads(model['metadata_json'].item())
def subset(model,n):
 meta=json.loads(json.dumps(metadata(model)));ne=meta['retained_even'];no=meta['retained_odd']
 if n>min(ne,no):raise ValueError('Requested cutoff exceeds available states')
 keep=np.r_[np.arange(n),ne+np.arange(n)];out={'energy':model['energy'][keep]}
 for key in ('O_sigma','O_epsilon','O_sigma_prime','O_aux'):out[key]=model[key][np.ix_(keep,keep)]
 meta['indices']={k:(v-ne+n if v>=ne else v) for k,v in meta['indices'].items()}
 meta.update(retained_even=n,retained_odd=n,parent_retained_even=ne,parent_retained_odd=no)
 out['metadata']=meta
 return out
def spectrum_centers(model):
 e=model['energy'];w=np.arange(0.,min(float(max(e)),2.0)+GAMMA/2,GAMMA/2)
 z=discover_peaks(w,absorption(e,model['O_sigma'],w),2)
 q=discover_peaks(w,absorption(e,model['O_epsilon'],w),1)
 wp,yp=sampled_peak(e,model['O_sigma'],z[1]);prime=fit_peak(wp,yp,z[1])
 return dict(sigma=float(z[0]),prime=prime['gap'],epsilon=float(q[0]))
def alpha_scan(model):
 centers=spectrum_centers(model);w=np.linspace(centers['prime']-12*GAMMA,centers['prime']+12*GAMMA,481);rows=[]
 for alpha in np.linspace(-.25,-.15,41):
  y=absorption(model['energy'],model['O_sigma']+alpha*model['O_aux'],w)
  fitted=fit_peak(w,y,centers['prime'],fixed_center=centers['prime'])
  rows.append(dict(alpha=float(alpha),weight=fitted['weight'],relative_rms=fitted['relative_rms']))
 df=pd.DataFrame(rows);p=np.polynomial.polynomial.polyfit(df.alpha,df.weight,2);optimum=-p[1]/(2*p[2])
 if not -.25<optimum<-.15 or p[2]<=0:raise ValueError('No internal positive-curvature spectral minimum')
 return float(optimum),df,centers
def frequency_estimate(energy,A,B,Q,first,output,normalization,eta):
 grid=response_grid(energy,A,B,Q,first,output,eta,halfwidth=4*eta,points=9)
 return canonical_laurent_fit(grid['delta_first'],grid['delta_output'],grid['response'],eta,degree=4,ground_normalization=normalization)['C_extracted']
def primary_result(model,alpha,steps=256,cycles=384,area=.0025):
 fit,_=calibrated_probe(model,spectrum_centers(model),alpha)
 cal={k:fit[k] for k in ('gap_sigma','gap_epsilon','M_sigma','M_epsilon')}
 e=model['energy'];spin=model['O_sigma']+alpha*model['O_aux'];q=model['O_epsilon']
 frequency=frequency_estimate(e,spin,spin,q,cal['gap_sigma'],cal['gap_epsilon'],cal['M_epsilon']*cal['M_sigma']**2,.002)
 signals,numerics,_=propagate(e,spin,q,cal,cycles=cycles,area=area,steps=steps)
 pulse=signals[0]/signals[-1];quadratic=(signals[1]+signals[2])/signals[-1]
 idx=metadata(model)['indices'];direct=float((spin[idx['epsilon'],idx['sigma']]/spin[idx['sigma'],0]).real)
 return dict(alpha=alpha,C_direct=direct,frequency_real=frequency.real,frequency_imag=frequency.imag,pulse_real=pulse.real,pulse_imag=pulse.imag,real_error=pulse.real-direct,complex_error=abs(pulse-direct),higher_real=(pulse-quadratic).real,higher_imag=(pulse-quadratic).imag,**cal,**numerics)
def mixed_result(model,channel,steps=256,cycles=384,area=.005):
 fits=calibrate_mixed_model(model);cal=fits[channel];local=dict(model);local['O_sigma_prime']=fits['beta']*model['O_sigma']-model['O_aux']
 first=channel=='epsilon_first';A=local['O_epsilon'] if first else local['O_sigma'];B=local['O_sigma'] if first else local['O_epsilon']
 frequency=frequency_estimate(local['energy'],A,B,local['O_sigma_prime'],cal['gap_intermediate'],cal['gap_output'],float(np.real(cal['M_first']*cal['M_middle']*np.conjugate(cal['M_readout']))),.01*fits['primary']['gap_output'])
 result=simulate_mixed_model(local,areas=(area,),channel=channel,cycles=cycles,ramp_cycles=6,steps_per_cycle=steps,sample_stride=64,calibration=cal)
 pulse=complex(np.asarray(result['C_full']).ravel()[0]);quadratic=complex(np.asarray(result['C_second']).ravel()[0]);idx=metadata(local)['indices']
 direct=float((local['O_sigma'][idx['sigma_prime'],idx['epsilon']]/local['O_sigma'][idx['sigma'],0] if first else local['O_epsilon'][idx['sigma_prime'],idx['sigma']]/local['O_epsilon'][idx['epsilon'],0]).real)
 return dict(C_direct=direct,frequency_real=frequency.real,frequency_imag=frequency.imag,pulse_real=pulse.real,pulse_imag=pulse.imag,real_error=pulse.real-direct,complex_error=abs(pulse-direct),higher_real=(pulse-quadratic).real,higher_imag=(pulse-quadratic).imag)
