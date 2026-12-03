"""Table S17: all 45 nominal/weak-drive paired free-log extrapolations.
Self-contained calculation: all project-specific functions are included below.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as _Namespace
import numpy as np
import pandas as pd

INPUT=Path(__file__).with_name('st_15.csv')

def load_paired_comparison():
    if not INPUT.is_file():
        raise FileNotFoundError('Run st_15_calc.py separately to produce st_15.csv first')
    data=pd.read_csv(INPUT,float_precision='round_trip')
    required={'record_type','protocol','model','field_index','field_offset',
              'extra_power','L_min','L_max','C_static','C_pulse_real',
              'C_pulse_imag','pulse_static_intercept_shift'}
    if not required.issubset(data.columns):raise ValueError('Incomplete Table S15 paired data')
    selected=data[(data.record_type=='paired')&(data.model=='free_log')]
    keys=['field_index','extra_power','L_min']
    nominal=selected[selected.protocol=='N768_A0.01'].copy()
    weak=selected[selected.protocol=='N1536_zero_area'].copy()
    if len(nominal)!=45 or len(weak)!=45 or nominal.duplicated(keys).any() or weak.duplicated(keys).any():
        raise ValueError('Expected 45 unique nominal and weak-drive paired fits')
    merged=nominal.merge(weak,on=keys,suffixes=('_nominal','_weak'),validate='one_to_one')
    if not np.allclose(merged.C_static_nominal,merged.C_static_weak,rtol=0,atol=1e-12):
        raise ValueError('Nominal and weak-drive fits must use the same static size sequence')
    return merged.sort_values(keys)

def calculate():
    data=load_paired_comparison();rows=[]
    for row in data.itertuples():
        rows.append(dict(field_index=int(row.field_index),field_offset=row.field_offset_nominal,
            family=f'F{int(row.extra_power)}',extra_power=int(row.extra_power),
            L_min=int(row.L_min),L_max=int(row.L_max_nominal),scale=1e5,
            e_direct=1e5*(row.C_static_nominal-.5),
            e_nominal=1e5*(row.C_pulse_real_nominal-.5),
            delta_nominal=1e5*row.pulse_static_intercept_shift_nominal,
            e_weak=1e5*(row.C_pulse_real_weak-.5),
            delta_weak=1e5*row.pulse_static_intercept_shift_weak,
            C_static=row.C_static_nominal,C_nominal_real=row.C_pulse_real_nominal,
            C_nominal_imag=row.C_pulse_imag_nominal,C_weak_real=row.C_pulse_real_weak,
            C_weak_imag=row.C_pulse_imag_weak))
    return pd.DataFrame(rows)

OUTPUT=Path(__file__).with_name('st_17.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
