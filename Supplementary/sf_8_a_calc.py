from pathlib import Path
import pandas as pd
INPUT=Path(__file__).with_name('st_53.csv')
OUTPUT=Path(__file__).with_name('sf_8_a.csv')
FAMILIES=('allowed_two','allowed_three_24')
L_MAX=28
def calculate():
 if not INPUT.exists():
  from st_53_calc import calculate as calculate_coefficients
  calculate_coefficients().to_csv(INPUT,index=False)
 data=pd.read_csv(INPUT)
 data=data[data.family.isin(FAMILIES)&data.candidate_id.str.startswith('gap_')&(data.L_max==L_MAX)]
 rows=[]
 for (kind,channel,family,lower),group in data.groupby(['fit_kind','channel','family','L_min']):
  if len(group)!=12:raise ValueError('Expected all twelve gap-only coupling candidates')
  rows.append(dict(fit_kind=kind,channel=channel,family=family,L_min=lower,L_max=L_MAX,minimum=group.C_infinite.min(),maximum=group.C_infinite.max(),median=group.C_infinite.median(),coupling_candidates=len(group)))
 return pd.DataFrame(rows)
if __name__=='__main__':
 calculate().to_csv(OUTPUT,index=False)
