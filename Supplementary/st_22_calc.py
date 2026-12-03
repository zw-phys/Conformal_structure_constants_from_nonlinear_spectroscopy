"""Table S22: separate retained-space and integration-step changes.
Self-contained calculation: all project-specific functions are included below.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as _Namespace
import numpy as np
import pandas as pd

INPUT=Path(__file__).with_name('st_21.csv')

def calculate():
    if not INPUT.is_file():
        raise FileNotFoundError('Run st_21_calc.py separately to produce st_21.csv first')
    data=pd.read_csv(INPUT,float_precision='round_trip')
    required={'channel','states','steps','frequency_real','frequency_imag','pulse_real','pulse_imag'}
    if not required.issubset(data.columns):raise ValueError('Incomplete Table S21 complex estimates')
    rows=[]
    for channel,label in (('bare','p'),('fixed_auxiliary','p_star'),('epsilon_first','m1'),('sigma_first','m2')):
        group=data[data.channel==channel]
        expected={(96,256),(128,256),(192,256),(192,512)}
        keys=list(zip(group.states.astype(int),group.steps.astype(int)))
        if len(keys)!=4 or set(keys)!=expected:
            raise ValueError(f'Expected exactly four retained-space/time-step cases: {channel}')
        cases={(int(r.states),int(r.steps)):r for r in group.itertuples()}
        base=cases[(192,256)];step=cases[(192,512)]
        frequency=lambda r:complex(r.frequency_real,r.frequency_imag)
        pulse=lambda r:complex(r.pulse_real,r.pulse_imag)
        rows.append(dict(channel=channel,channel_label=label,
            delta_cut_frequency=max(abs(frequency(cases[(n,256)])-frequency(base)) for n in (96,128)),
            delta_cut_pulse=max(abs(pulse(cases[(n,256)])-pulse(base)) for n in (96,128)),
            delta_step_pulse=abs(pulse(step)-pulse(base))))
    return pd.DataFrame(rows)

OUTPUT=Path(__file__).with_name('st_22.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
