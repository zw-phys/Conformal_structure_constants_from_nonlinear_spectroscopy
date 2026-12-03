from pathlib import Path
import numpy as np
import pandas as pd
import st_49_calc as ising
import mixed_model_calc as mixed
import linear_calibration_calc as linear
import tci_validation_calc as tci
TFIC_LENGTHS=(20,22,24,26)
LENGTHS=range(6,27,2)
WORKING_FIELD=1.08387382
G=.856
FIXED_ALPHA=-.19598
OUTPUT=Path(__file__).with_name('st_51.csv')

def primary_calibration(energy,spin,readout,sigma,epsilon):
    fs=linear.fit_peak(**linear.simulated_peak_scan(energy,spin[:,0],energy[sigma]))
    fe=linear.fit_peak(**linear.simulated_peak_scan(energy,readout[:,0],energy[epsilon]))
    return dict(gap_intermediate=fs['gap'],gap_output=fe['gap'],M_first=fs['amplitude'],M_middle=fs['amplitude'],M_readout=fe['amplitude'])

def extract_frequency(samples,calibration):
    return mixed.canonical_laurent_fit(samples['delta_first'],samples['delta_output'],samples['response'],samples['eta'],ground_normalization=calibration['M_first']*calibration['M_middle']*calibration['M_readout'])['C_extracted']

def extract_pulse(signal,reference):
    return complex(signal)/complex(reference)

def measure(energy,A,B,Q,calibration,model=None,channel='primary',cycles=384,area=.0025,steps=256,ramp=6):
    eta=.001*min(calibration['gap_intermediate'],calibration['gap_output']-calibration['gap_intermediate'])
    samples=mixed.response_grid(energy,A,B,Q,calibration['gap_intermediate'],calibration['gap_output'],eta,points=9)
    frequency=extract_frequency(samples,calibration)
    if model is not None:
        raw=mixed.simulate_mixed_model(model,(area,),cycles=cycles,ramp_cycles=ramp,steps_per_cycle=steps,sample_stride=16,channel=channel,calibration=calibration)
        pulse=extract_pulse(raw['s_full'][0],raw['K'][0])
    else:
        c=dict(gap_sigma=calibration['gap_intermediate'],gap_epsilon=calibration['gap_output'],M_sigma=calibration['M_first'],M_epsilon=calibration['M_readout'])
        signals,_,_=tci.propagate(energy,A,Q,c,cycles=cycles,ramp_cycles=ramp,area=area,steps=steps)
        pulse=extract_pulse(signals[0],signals[3])
    return dict(frequency_real=frequency.real,frequency_imag=frequency.imag,pulse_real=pulse.real,pulse_imag=pulse.imag)

def calculate():
    rows=[]
    for family,lengths,j2,field in [('TFIC',TFIC_LENGTHS,0.,1.),('NI',LENGTHS,.05,WORKING_FIELD)]:
        for L in lengths:
            orbits=ising.make_orbits(L)
            E,z,q,meta=ising.projected_model(L,j2,field,orbits,np.random.default_rng(2718),states_per_parity=64)
            ne=meta['retained_even'];cal=primary_calibration(E,z,q,ne,1)
            result=measure(E,z,z,q,cal,cycles=768,area=.01,steps=128,ramp=8)
            rows.append(dict(model=family,L=L,channel='primary',**result,audit_direct=float((z[1,ne]/z[0,ne]).real)))
    for L in LENGTHS:
        model=mixed.build_mixed_model(L,g=G,states=10000 if L<=12 else 96)
        cal=linear.calibrate_mixed_model(model);model['O_sigma_prime']=cal['beta']*model['O_sigma']-model['O_aux']
        E=model['energy'];z=model['O_sigma'];q=model['O_epsilon'];aux=model['O_aux'];ix=model['metadata']['indices'];s=ix['sigma'];e=ix['epsilon'];p=ix['sigma_prime']
        cases=[('primary',0.),('aux_fixed',FIXED_ALPHA)]
        if L in (18,26):cases.append(('aux_recalibrated',tci.alpha_scan(model)[0]))
        for channel,alpha in cases:
            probe=z+alpha*aux;c=primary_calibration(E,probe,q,s,e)
            result=measure(E,probe,probe,q,c)
            rows.append(dict(model='TCI',L=L,channel=channel,alpha=alpha,**result,audit_direct=float((probe[e,s]/probe[0,s]).real)))
        for channel,A,B in [('epsilon_first',q,z),('sigma_first',z,q)]:
            result=measure(E,A,B,model['O_sigma_prime'],cal[channel],model=model,channel=channel,area=.005)
            direct=z[p,e]/z[s,0] if channel=='epsilon_first' else q[p,s]/q[e,0]
            rows.append(dict(model='TCI',L=L,channel=channel,**result,audit_direct=float(direct.real)))
    return pd.DataFrame(rows)

if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
