from pathlib import Path
import pandas as pd
import tci_validation_calc as tci
HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'sf_7_a.csv'
def calculate():
 source=HERE/'st_47.csv'
 if source.exists():
  table=pd.read_csv(source)
  return table[['L','alpha_scanned','fitted_weight','alpha_optimum']].drop_duplicates().sort_values(['L','alpha_scanned'])
 rows=[]
 for L in (18,26):
  model=tci.build_mixed_model(L,g=.856,states=96)
  alpha,scan,_=tci.alpha_scan(model)
  rows.extend(dict(L=L,alpha_scanned=r['alpha'],fitted_weight=r['weight'],alpha_optimum=alpha) for r in scan.to_dict('records'))
 return pd.DataFrame(rows)
if __name__=='__main__':calculate().to_csv(OUTPUT,index=False)
