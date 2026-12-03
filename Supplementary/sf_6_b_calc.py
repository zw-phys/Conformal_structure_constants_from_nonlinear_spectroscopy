"""Supplementary Fig. S6(b): CSV view of original complex extraction errors; preserves saved full-precision errors without a second diagonalization.
Self-contained calculation: all project-specific functions are included below.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as _Namespace
import numpy as np
import pandas as pd

INPUT=Path(__file__).with_name('sf_6_a.csv')
REQUIRED_COLUMNS=['L', 'g', 'channel', 'readout', 'C_real', 'C_imag', 'audit_C_direct', 'audit_C_direct_imag', 'audit_complex_error']
def read_input():
 if not INPUT.is_file():
  raise FileNotFoundError(f'Missing CSV input: {INPUT}. Run {INPUT.stem}_calc.py first.')
 table=pd.read_csv(INPUT,float_precision='round_trip')
 missing=set(REQUIRED_COLUMNS)-set(table.columns)
 if missing:raise ValueError(f'Missing CSV columns in {INPUT}: {sorted(missing)}')
 return table
def calculate():
 return read_input()[['L', 'g', 'channel', 'readout', 'C_real', 'C_imag', 'audit_C_direct', 'audit_C_direct_imag', 'audit_complex_error']].copy()

OUTPUT=Path(__file__).with_name('sf_6_b.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
