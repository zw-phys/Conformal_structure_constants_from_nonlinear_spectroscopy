from pathlib import Path
from math import gamma
import pandas as pd
import tci_validation_calc as tci
OUTPUT=Path(__file__).with_name('st_46.csv')
def calculate():
 model=tci.build_mixed_model(26,g=.856,states=192)
 rows=[]
 for n in (96,128):
  sub=tci.subset(model,n);alpha,_,_=tci.alpha_scan(sub)
  bare=tci.primary_result(sub,0.,256)
  for name,value in [('rounded',-.19838),('spectral_minimum',alpha)]:
   for steps in (256,512):
    result=tci.primary_result(sub,value,steps)
    # The CFT value enters this posterior comparison only, never extraction.
    cft=(gamma(4/5)*gamma(2/5)**3/(gamma(1/5)*gamma(3/5)**3))**.5
    improvement=abs(bare['pulse_real']-cft)/abs(result['pulse_real']-cft)
    rows.append(dict(L=26,states=n,calibration=name,steps=steps,bare_pulse_real=bare['pulse_real'],bare_pulse_imag=bare['pulse_imag'],CFT_reference=cft,improvement_vs_bare256=improvement,**result))
 return pd.DataFrame(rows)
if __name__=='__main__':calculate().to_csv(OUTPUT,index=False)
