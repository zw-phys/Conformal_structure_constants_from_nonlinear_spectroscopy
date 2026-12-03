from pathlib import Path
import pandas as pd
import tci_validation_calc as tci
OUTPUT=Path(__file__).with_name('st_47.csv')
def calculate():
 rows=[]
 for L in (18,26):
  model=tci.build_mixed_model(L,g=.856,states=96)
  alpha,scan,_=tci.alpha_scan(model);result=tci.primary_result(model,alpha,256)
  for r in scan.to_dict('records'):
   rows.append(dict(L=L,alpha_scanned=r['alpha'],fitted_weight=r['weight'],spectral_relative_rms=r['relative_rms'],alpha_optimum=alpha,**result))
 return pd.DataFrame(rows)
if __name__=='__main__':calculate().to_csv(OUTPUT,index=False)
