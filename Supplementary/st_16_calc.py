"""Table S16: field/family ranges over all five paired free-log windows.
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
    for (field_index,power),group in data.groupby(['field_index','extra_power'],sort=True):
        if len(group)!=5:raise ValueError('Expected all five lower-size cutoffs per group')
        static=1e5*(group.C_static_nominal-.5)
        nominal=1e5*(group.C_pulse_real_nominal-.5)
        weak=1e5*(group.C_pulse_real_weak-.5)
        rows.append(dict(field_index=int(field_index),field_offset=float(group.field_offset_nominal.iloc[0]),
            family=f'F{int(power)}',extra_power=int(power),size_windows=len(group),scale=1e5,
            static_minimum=float(static.min()),static_maximum=float(static.max()),
            nominal_minimum=float(nominal.min()),nominal_maximum=float(nominal.max()),
            weak_minimum=float(weak.min()),weak_maximum=float(weak.max()),
            max_abs_weak_shift=float(1e5*group.pulse_static_intercept_shift_weak.abs().max())))
    return pd.DataFrame(rows)

OUTPUT=Path(__file__).with_name('st_16.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
