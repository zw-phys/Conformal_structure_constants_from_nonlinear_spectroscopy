"""Spectrum-fixed and duration/weak-drive paired extrapolation checks.

Uses the same full-sector solver and explicit four-phase NumPy RK4 as st_49_calc.
No stored fit outputs or prescribed intercept are read. The two-area zero-drive
estimate removes the leading A^2 correction at fixed pulse duration.
Run: python st_50_calc.py. Writes st_50.csv beside this script.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from st_49_calc import _compute_series, _paired_fits, _spectral_calibration
from st_49_calc import (make_orbits, projected_model, finite_pulse,
                        WORKING_FIELD, RNG_SEED)

OUTPUT = Path(__file__).with_name("st_50.csv")
CONTROL_OUTPUT = Path(__file__).with_name("st_50_controls.csv")
PROTOCOLS = ((768, 0.01), (1536, 0.01), (1536, 0.005))


def calculate():
    all_rows = _compute_series(PROTOCOLS)
    nominal = [r for r in all_rows if r["cycles"] == 768 and r["area"] == 0.01]
    kappa = _spectral_calibration(nominal)
    output = []
    for cycles, area in PROTOCOLS:
        rows = [r for r in all_rows if r["cycles"] == cycles and r["area"] == area]
        label = f"N{cycles}_A{area:g}"
        output.extend(_paired_fits(rows, label, kappa=kappa))
        if cycles != 768:
            output.extend(_paired_fits(rows, label))
    high = [r for r in all_rows if r["cycles"] == 1536 and r["area"] == 0.01]
    low = [r for r in all_rows if r["cycles"] == 1536 and r["area"] == 0.005]
    rows = []
    for h, l in zip(high, low):
        if (h["L"], h["field_index"]) != (l["L"], l["field_index"]):
            raise ValueError("Mismatched weak-drive comparison")
        value = (4*complex(l["C_real"],l["C_imag"])-complex(h["C_real"],h["C_imag"]))/3
        rows.append(dict(l, C_real=value.real, C_imag=value.imag))
    output.extend(_paired_fits(rows, "N1536_zero_area"))
    output.extend(_paired_fits(rows, "N1536_zero_area", kappa=kappa))
    return pd.DataFrame(output)


def calculate_controls():
    output = []
    for length in (6, 26):
        orbits = make_orbits(length)
        baseline = None
        for retained, resolutions in ((64, (128, 256)), (96, (128,))):
            if length == 6 and retained == 96:
                continue
            energy, spin, readout, static = projected_model(
                length, 0.05, WORKING_FIELD, orbits,
                np.random.default_rng(RNG_SEED), states_per_parity=retained)
            args = (energy, spin, readout, static["gap_sigma"],
                    static["gap_epsilon"], static["M_sigma"], static["M_epsilon"])
            for steps in resolutions:
                result = finite_pulse(*args, measure_cycles=1536,
                                      nominal_area=0.005, steps_per_cycle=steps)
                value = complex(result["C_real"], result["C_imag"])
                if retained == 64 and steps == 128:
                    baseline = value
                    continue
                difference = value - baseline
                output.append(dict(L=length, states_per_parity=retained,
                    steps_per_cycle=steps, N=1536, area=0.005,
                    C_real=value.real, C_imag=value.imag,
                    difference_real=difference.real,
                    difference_imag=difference.imag,
                    difference_complex=abs(difference)))
    return pd.DataFrame(output)


def main():
    calculate().to_csv(OUTPUT, index=False)
    calculate_controls().to_csv(CONTROL_OUTPUT, index=False)


if __name__ == "__main__":
    main()
