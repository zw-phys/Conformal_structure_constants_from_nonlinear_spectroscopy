"""Supplementary Fig. S8(a): Original twelve-coupling min/max/median sensitivity aggregation, restricted to this panel channel.
Self-contained calculation: all project-specific functions are included below.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as _Namespace
import numpy as np
import pandas as pd

INPUT=Path(__file__).with_name('st_20.csv')
REQUIRED_COLUMNS=['record_type', 'fit_kind', 'channel', 'family', 'candidate_id', 'L_min', 'L_max', 'C_infinite']
def read_input():
 if not INPUT.is_file():
  raise FileNotFoundError(f'Missing CSV input: {INPUT}. Run {INPUT.stem}_calc.py first.')
 table=pd.read_csv(INPUT,float_precision='round_trip')
 missing=set(REQUIRED_COLUMNS)-set(table.columns)
 if missing:raise ValueError(f'Missing CSV columns in {INPUT}: {sorted(missing)}')
 return table
CHANNEL='epsilon_first'
FAMILIES=('allowed_two','allowed_three_24')
L_MAX=28
def calculate():
 data=read_input()
 data=data[(data.record_type=='fit')&(data.channel==CHANNEL)]
 data=data[data.family.isin(FAMILIES)&data.candidate_id.str.startswith('gap_',na=False)&(data.L_max==L_MAX)]
 if data.empty:raise ValueError(f'No eligible fit rows for {CHANNEL} in {INPUT}')
 rows=[]
 for (kind,channel,family,lower),group in data.groupby(['fit_kind','channel','family','L_min']):
  if len(group)!=12:raise ValueError('Expected all twelve gap-only coupling candidates')
  rows.append(dict(fit_kind=kind,channel=channel,family=family,L_min=lower,L_max=L_MAX,minimum=group.C_infinite.min(),maximum=group.C_infinite.max(),median=group.C_infinite.median(),coupling_candidates=len(group)))
 return pd.DataFrame(rows)

OUTPUT=Path(__file__).with_name('sf_8_a.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
