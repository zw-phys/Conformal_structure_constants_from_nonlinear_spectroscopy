from pathlib import Path
import pandas as pd
import tci_validation_calc as tci
OUTPUT=Path(__file__).with_name('st_48.csv')
def calculate():
 calibration_model=tci.build_mixed_model(18,g=.856,states=96)
 alpha,_,_=tci.alpha_scan(calibration_model)
 model=tci.build_mixed_model(26,g=.856,states=192);rows=[]
 for n in (96,128,192):
  sub=tci.subset(model,n)
  for steps in ((256,512) if n==192 else (256,)):
   for name,value in [('bare',0.),('fixed_auxiliary',alpha)]:
    rows.append(dict(L=26,states=n,channel=name,steps=steps,**tci.primary_result(sub,value,steps)))
   for channel in ('epsilon_first','sigma_first'):
    rows.append(dict(L=26,states=n,channel=channel,steps=steps,**tci.mixed_result(sub,channel,steps)))
 return pd.DataFrame(rows)
if __name__=='__main__':calculate().to_csv(OUTPUT,index=False)
