from pathlib import Path
import numpy as np
import pandas as pd
import mixed_model_calc as mixed
import linear_calibration_calc as linear
LENGTHS=range(6,27,2)
G=.856
STATES=96
CYCLES=384
RAMP=6
AREA=.005
STEPS=256
SCAN_LENGTHS=(14,26)
DURATIONS=(96,192,768,1536)
SCAN_AREAS=(.0025,.01,.02)
OUTPUT=Path(__file__).with_name('st_52.csv')
def calculate():
    rows=[]
    for L in LENGTHS:
        model=mixed.build_mixed_model(L,g=G,states=10000 if L<=12 else STATES)
        fitted=linear.calibrate_mixed_model(model)
        model['O_sigma_prime']=fitted['beta']*model['O_sigma']-model['O_aux']
        calibration=fitted['sigma_first']
        cases=[('size',CYCLES,(AREA,),STEPS)]
        if L in SCAN_LENGTHS:
            cases += [('duration',N,(AREA,),STEPS) for N in DURATIONS]
            cases += [('area',CYCLES,SCAN_AREAS,STEPS),('step',CYCLES,(AREA,),2*STEPS)]
        for kind,N,areas,steps in cases:
            result=mixed.simulate_mixed_model(model,areas,cycles=N,ramp_cycles=RAMP,steps_per_cycle=steps,sample_stride=16,channel='sigma_first',calibration=calibration)
            # Posterior matrix-element audit; never supplied to extraction.
            idx=model['metadata']['indices'];direct=model['O_epsilon'][idx['sigma_prime'],idx['sigma']]/model['O_epsilon'][idx['epsilon'],idx['ground']]
            for i,area in enumerate(areas):
                full=result['C_full'][i];second=result['C_second'][i]
                rows.append(dict(L=L,g=G,kind=kind,cycles=N,area=area,steps=steps,C_real=full.real,C_imag=full.imag,quadratic_real=second.real,quadratic_imag=second.imag,background_real=(second-direct).real,background_imag=(second-direct).imag,higher_real=(full-second).real,higher_imag=(full-second).imag,audit_direct_real=direct.real,audit_direct_imag=direct.imag))
    return pd.DataFrame(rows)
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
