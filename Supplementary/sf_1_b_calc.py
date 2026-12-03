"""Supplementary Fig. S1(b): Original imaginary residual column selection/renaming from sf4b main; same complex response as panel a.
Self-contained calculation: all project-specific functions are included below.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as _Namespace
import numpy as np
import pandas as pd

INPUT=Path(__file__).with_name('sf_1_a.csv')
REQUIRED_COLUMNS=['image_row', 'image_column', 'delta1_eta', 'deltaSigma_eta', 'response_imag', 'fit_imag', 'residual_imag', 'L', 'eta', 'background_degree', 'n_even', 'n_odd', 'fit_points', 'fit_rank']
def read_input():
 if not INPUT.is_file():
  raise FileNotFoundError(f'Missing CSV input: {INPUT}. Run {INPUT.stem}_calc.py first.')
 table=pd.read_csv(INPUT,float_precision='round_trip')
 missing=set(REQUIRED_COLUMNS)-set(table.columns)
 if missing:raise ValueError(f'Missing CSV columns in {INPUT}: {sorted(missing)}')
 return table
def calculate():
 result=read_input()
 return result[['image_row', 'image_column', 'delta1_eta', 'deltaSigma_eta', 'response_imag', 'fit_imag', 'residual_imag', 'L', 'eta', 'background_degree', 'n_even', 'n_odd', 'fit_points', 'fit_rank']].rename(columns={'response_imag':'response','fit_imag':'fit','residual_imag':'residual'})

OUTPUT=Path(__file__).with_name('sf_1_b.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
