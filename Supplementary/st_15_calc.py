"""Table S15: all-window protocol summaries and their underlying paired fits.
Self-contained calculation: all project-specific functions are included below.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as _Namespace
import numpy as np
import pandas as pd

# Original implementation: st_49_calc.py
def _define_st_49_calc():
    import csv
    from pathlib import Path
    import sys
    sys.dont_write_bytecode = True
    from time import perf_counter
    from types import ModuleType
    import numpy as np
    import pandas as pd
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigsh
    except ImportError as error:
        if '_spropack' not in str(error) or '__thread_bss' not in str(error):
            raise

        def unavailable_propack(*args, **kwargs):
            raise ImportError('The installed SciPy PROPACK extension could not load')
        svd_module = ModuleType('scipy.sparse.linalg._svdp')
        svd_module._svdp = unavailable_propack
        sys.modules[svd_module.__name__] = svd_module
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import eigsh
    LENGTHS = range(6, 27, 2)
    MODELS = (('Ising', 0.0, 1.0), ('Retuned J2=0.05', 0.05, 1.08387382))
    J1 = 1.0
    STATES_PER_PARITY = 64
    EIGEN_TOLERANCE = 1e-11
    RNG_SEED = 2718
    MEASURE_CYCLES = 768
    RAMP_CYCLES = 8
    STEPS_PER_CYCLE = 128
    NOMINAL_AREA = 0.01
    ORBIT_BATCH = 1 << 20
    ROW_BATCH = 1 << 15
    OUTPUT = Path(__file__).with_name('st_49.csv')

    def rotate(words, shift, length, mask):
        return words << shift & mask | words >> length - shift

    def make_orbits(length):
        """Represent each translation/complement orbit by its smallest bit string."""
        half = 1 << length - 1
        mask = 2 * half - 1
        batches = []
        for start in range(0, half, ORBIT_BATCH):
            words = np.arange(start, min(start + ORBIT_BATCH, half), dtype=np.uint32)
            for shift in range(1, length):
                shifted = rotate(words, shift, length, mask)
                words = words[(words <= shifted) & (words <= mask ^ shifted)]
            batches.append(words)
        words = np.concatenate(batches)
        labels = np.arange(1, len(words) + 1, dtype=np.int32)
        lookup = np.empty(half, dtype=np.int32)
        period = np.full(len(words), length, dtype=np.int32)
        self_complement = np.zeros(len(words), dtype=bool)
        shifted = words
        lookup[words] = labels
        for shift in range(1, length):
            shifted = rotate(shifted, 1, length, mask)
            period[(period == length) & (shifted == words)] = shift
            self_complement |= shifted == mask ^ words
            flipped = shifted >= half
            key = np.where(flipped, mask ^ shifted, shifted)
            lookup[key] = np.where(flipped, -labels, labels)
        orbit_size = np.where(self_complement, period, 2 * period)
        odd_allowed = ~self_complement
        d1 = length - 2 * np.bitwise_count(words ^ rotate(words, 1, length, mask)).astype(int)
        d2 = length - 2 * np.bitwise_count(words ^ rotate(words, 2, length, mask)).astype(int)
        magnetization = (length - 2 * np.bitwise_count(words).astype(int)) / length
        return (words, lookup, orbit_size, odd_allowed, d1, d2, magnetization)

    def hamiltonian(length, j2, field, orbits, parity):
        """Build one full symmetry block in CSR form, without a dense 2**L matrix."""
        words, lookup, orbit_size, odd_allowed, d1, d2, _ = orbits
        half = 1 << length - 1
        mask = 2 * half - 1
        active = np.arange(len(words), dtype=np.int32)
        if parity == -1:
            active = active[odd_allowed]
        dimension = len(active)
        sector_index = np.full(len(words), -1, dtype=np.int32)
        sector_index[active] = np.arange(dimension, dtype=np.int32)
        flips = np.uint32(1) << np.arange(length, dtype=np.uint32)
        columns = np.empty((dimension, length + 1), dtype=np.int32)
        values = np.empty(columns.shape, dtype=np.float64)
        for start in range(0, dimension, ROW_BATCH):
            stop = min(start + ROW_BATCH, dimension)
            source = active[start:stop]
            flipped_words = words[source, None] ^ flips
            complemented = flipped_words >= half
            key = np.where(complemented, mask ^ flipped_words, flipped_words)
            labels = lookup[key]
            target = np.abs(labels) - 1
            col = sector_index[target]
            amplitude = -field * np.sqrt(orbit_size[source, None] / orbit_size[target])
            if parity == -1:
                amplitude[(labels < 0) != complemented] *= -1
                amplitude[col < 0] = 0
                col[col < 0] = 0
            columns[start:stop, :-1] = col
            values[start:stop, :-1] = amplitude
            columns[start:stop, -1] = np.arange(start, stop)
            values[start:stop, -1] = -J1 * d1[source] - j2 * d2[source]
        offsets = (length + 1) * np.arange(dimension + 1, dtype=np.int32)
        return csr_matrix((values.ravel(), columns.ravel(), offsets), shape=(dimension, dimension))

    def low_states(matrix, rng, states_per_parity=STATES_PER_PARITY):
        """Retain the lowest states or the complete sector at small L."""
        dimension = matrix.shape[0]
        if dimension <= states_per_parity:
            energy, vectors = np.linalg.eigh(matrix.toarray())
        else:
            energy, vectors = eigsh(matrix, k=states_per_parity, which='SA', tol=EIGEN_TOLERANCE, ncv=min(dimension, 2 * states_per_parity + 1), v0=rng.standard_normal(dimension))
            order = np.argsort(energy)
            energy, vectors = (energy[order], vectors[:, order])
        residual = max((np.linalg.norm(matrix @ vectors[:, i] - energy[i] * vectors[:, i]) for i in range(len(energy))))
        if not np.isfinite(residual) or residual > 1e-07:
            raise ValueError(f'Invalid eigensolution: maximum residual {residual}')
        return (energy, vectors, residual)

    def projected_model(length, j2, field, orbits, rng, *, states_per_parity=STATES_PER_PARITY):
        even_h = hamiltonian(length, j2, field, orbits, 1)
        dimension_even = even_h.shape[0]
        even_e, even_v, residual_even = low_states(even_h, rng, states_per_parity)
        del even_h
        odd_h = hamiltonian(length, j2, field, orbits, -1)
        dimension_odd = odd_h.shape[0]
        odd_e, odd_v, residual_odd = low_states(odd_h, rng, states_per_parity)
        del odd_h
        _, _, _, odd_allowed, d1, d2, magnetization = orbits
        bridge = even_v[odd_allowed].T @ (magnetization[odd_allowed, None] * odd_v)
        diagonal = (1 + J1 / field) * d1 + j2 / field * d2
        qe = (even_v.T @ (diagonal[:, None] * even_v) + np.diag(even_e / field)) / length
        qo = (odd_v.T @ (diagonal[odd_allowed, None] * odd_v) + np.diag(odd_e / field)) / length
        del even_v, odd_v
        sign_even = np.ones(len(even_e))
        sign_odd = np.ones(len(odd_e))
        sign_even[1] = np.sign(qe[1, 0])
        sign_odd[0] = np.sign(bridge[0, 0])
        bridge *= sign_even[:, None] * sign_odd[None, :]
        qe *= sign_even[:, None] * sign_even[None, :]
        qo *= sign_odd[:, None] * sign_odd[None, :]
        ne, no = (len(even_e), len(odd_e))
        energy = np.concatenate((even_e, odd_e)) - even_e[0]
        spin = np.zeros((ne + no, ne + no), dtype=np.complex128)
        spin[:ne, ne:] = bridge
        spin[ne:, :ne] = bridge.T
        readout = np.zeros_like(spin)
        readout[:ne, :ne] = qe
        readout[ne:, ne:] = qo
        readout -= qe[0, 0] * np.eye(ne + no)
        gap_sigma, gap_epsilon = (energy[ne], energy[1])
        m_sigma, m_epsilon = (bridge[0, 0], qe[1, 0])
        if not (0 < gap_sigma < gap_epsilon and m_sigma > 0 and (m_epsilon > 0)):
            raise ValueError(f'Invalid target transitions at L={length}, J2={j2}')
        static = dict(ground_energy=even_e[0], gap_sigma=gap_sigma, gap_epsilon=gap_epsilon, M_sigma=m_sigma, M_epsilon=m_epsilon, B_epsilon_sigma=bridge[1, 0], C_direct=bridge[1, 0] / m_sigma, dimension_even=dimension_even, dimension_odd=dimension_odd, retained_even=ne, retained_odd=no, spectral_cutoff_even=energy[ne - 1], spectral_cutoff_odd=energy[-1], eigen_residual=max(residual_even, residual_odd))
        return (energy, spin, readout, static)

    def pulse_derivative(state, reference, phase, field, first_phase, second_phase, spin, m_sigma):
        derivative = -1j * field * phase.conj()[:, None] * (spin @ (phase[:, None] * state))
        reference_derivative = np.empty_like(reference)
        reference_derivative[0] = -1j * m_sigma * field * first_phase
        reference_derivative[1] = -1j * m_sigma * field * second_phase * reference[0]
        return (derivative, reference_derivative)

    def finite_pulse(energy, spin, readout, gap_sigma, gap_epsilon, m_sigma, m_epsilon, *, steps_per_cycle=STEPS_PER_CYCLE, measure_cycles=MEASURE_CYCLES, nominal_area=NOMINAL_AREA):
        period = 2 * np.pi / gap_epsilon
        dt = period / steps_per_cycle
        ramp_time = RAMP_CYCLES * period
        measure_time = measure_cycles * period
        total_time = ramp_time + measure_time
        drive_amplitude = nominal_area / total_time
        nsteps = (RAMP_CYCLES + measure_cycles) * steps_per_cycle
        first_sample = RAMP_CYCLES * steps_per_cycle
        times = np.arange(2 * nsteps + 1) * (dt / 2)
        envelope = np.ones_like(times)
        ramp = times < ramp_time
        envelope[ramp] = np.sin(np.pi * times[ramp] / (2 * ramp_time)) ** 2
        sign1 = np.array([1.0, -1.0, 1.0, -1.0])
        sign2 = np.array([1.0, 1.0, -1.0, -1.0])
        fields = drive_amplitude * envelope[:, None] * (np.cos(gap_sigma * times)[:, None] * sign1 + np.cos((gap_epsilon - gap_sigma) * times)[:, None] * sign2)
        phases = np.exp(-1j * times[:, None] * energy)
        first_phases = np.exp(1j * gap_sigma * times)
        second_phases = np.exp(1j * (gap_epsilon - gap_sigma) * times)
        lock_phases = np.exp(-1j * gap_epsilon * times[::2])
        state = np.zeros((len(energy), 4), dtype=np.complex128)
        state[0] = 1
        reference = np.zeros((2, 4), dtype=np.complex128)
        signal_sum = np.zeros(4, dtype=np.complex128)
        reference_sum = np.zeros(4, dtype=np.complex128)
        max_norm_error = 0.0
        for step in range(nsteps + 1):
            index = 2 * step
            if step >= first_sample:
                psi = phases[index, :, None] * state
                measured = np.sum(psi.conj() * (readout @ psi), axis=0).real
                reference_readout = 2 * m_epsilon * (reference[1] * lock_phases[step]).real
                weight = 0.5 if step in (first_sample, nsteps) else 1.0
                signal_sum += weight * measured * lock_phases[step]
                reference_sum += weight * reference_readout * lock_phases[step]
            max_norm_error = max(max_norm_error, float(np.max(abs(np.sum(abs(state) ** 2, axis=0) - 1))))
            if step == nsteps:
                break
            k1, r1 = pulse_derivative(state, reference, phases[index], fields[index], first_phases[index], second_phases[index], spin, m_sigma)
            k2, r2 = pulse_derivative(state + dt * k1 / 2, reference + dt * r1 / 2, phases[index + 1], fields[index + 1], first_phases[index + 1], second_phases[index + 1], spin, m_sigma)
            k3, r3 = pulse_derivative(state + dt * k2 / 2, reference + dt * r2 / 2, phases[index + 1], fields[index + 1], first_phases[index + 1], second_phases[index + 1], spin, m_sigma)
            k4, r4 = pulse_derivative(state + dt * k3, reference + dt * r3, phases[index + 2], fields[index + 2], first_phases[index + 2], second_phases[index + 2], spin, m_sigma)
            state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            reference += dt * (r1 + 2 * r2 + 2 * r3 + r4) / 6
        weights = np.array([1.0, -1.0, -1.0, 1.0]) / 4
        signal = 2 * dt / measure_time * (signal_sum @ weights)
        kernel = 2 * dt / measure_time * (reference_sum @ weights)
        if abs(kernel) == 0 or max_norm_error > 1e-07:
            raise ValueError(f'Invalid pulse: |kernel|={abs(kernel)}, norm error={max_norm_error}')
        coefficient = signal / kernel
        if not np.all(np.isfinite([signal, kernel, coefficient])):
            raise ValueError('Nonfinite finite-pulse result')
        return dict(C_real=coefficient.real, C_imag=coefficient.imag, S_real=signal.real, S_imag=signal.imag, K_real=kernel.real, K_imag=kernel.imag, max_norm_error=max_norm_error, lambda_value=drive_amplitude, dt=dt, T_ramp=ramp_time, T_measure=measure_time, resolution=2 * np.pi / measure_time, actual_envelope_area=drive_amplitude * (measure_time + ramp_time / 2))
    FIELD_OFFSETS = (-1.2e-07, 0.0, 2.8e-07)
    FIT_MIN_LENGTHS = (6, 8, 10, 12, 14)
    EXTRA_POWERS = (0, 3, 4)
    WORKING_FIELD = MODELS[1][2]

    def _least_squares(design, values):
        norms = np.linalg.norm(design, axis=0)
        beta, _, rank, singular = np.linalg.lstsq(design / norms, values, rcond=None)
        if rank != design.shape[1]:
            raise ValueError('Rank-deficient extrapolation design')
        weights = np.linalg.pinv(design / norms)[0] / norms[0]
        return (beta / norms, weights, singular[0] / singular[-1])

    def _compute_series(protocols=((768, 0.01),)):
        rows = []
        for length in LENGTHS:
            orbits = make_orbits(length)
            for field_index, offset in enumerate(FIELD_OFFSETS):
                field = WORKING_FIELD + offset
                energy, spin, readout, static = projected_model(length, 0.05, field, orbits, np.random.default_rng(RNG_SEED), states_per_parity=STATES_PER_PARITY)
                args = (energy, spin, readout, static['gap_sigma'], static['gap_epsilon'], static['M_sigma'], static['M_epsilon'])
                for cycles, area in protocols:
                    pulse = finite_pulse(*args, measure_cycles=cycles, nominal_area=area, steps_per_cycle=128)
                    rows.append(dict(L=length, h=field, field_index=field_index, field_offset=offset, cycles=cycles, area=area, **static, **pulse))
        return rows

    def _spectral_calibration(rows):
        selected = sorted((r for r in rows if r['field_index'] == 1 and r['L'] >= 10), key=lambda r: r['L'])
        lengths = np.array([r['L'] for r in selected], dtype=float)
        design = np.column_stack((np.ones(len(lengths)), lengths ** (-2), lengths ** (-3), lengths ** (-4)))
        spin = _least_squares(design, lengths * np.array([r['gap_sigma'] for r in selected]))[0]
        energy = _least_squares(design, lengths * np.array([r['gap_epsilon'] for r in selected]))[0]
        velocity = 4 * spin[0] / np.pi
        return -3 * (energy[1] + 16 * spin[1]) / (8 * np.pi * velocity)

    def _paired_fits(rows, protocol, kappa=None):
        output = []
        for field_index in range(3):
            selected = sorted((r for r in rows if r['field_index'] == field_index), key=lambda r: r['L'])
            lengths = np.array([r['L'] for r in selected], dtype=float)
            static = np.array([r['C_direct'] for r in selected])
            pulse = np.array([complex(r['C_real'], r['C_imag']) for r in selected])
            if list(lengths) != list(LENGTHS):
                raise ValueError('Incomplete size series')
            for extra in EXTRA_POWERS:
                for lower in FIT_MIN_LENGTHS:
                    keep = lengths >= lower
                    l = lengths[keep]
                    columns = [np.ones(len(l)), l ** (-2), np.log(l) / l ** 2] if kappa is None else [1 + kappa * np.log(l) / l ** 2, l ** (-2)]
                    if extra:
                        columns.append(l ** (-extra))
                    design = np.column_stack(columns)
                    bs, weights, condition = _least_squares(design, static[keep])
                    bp, _, _ = _least_squares(design, pulse[keep])
                    shift = bp[0].real - bs[0]
                    if abs(shift - weights @ (pulse[keep].real - static[keep])) > 1e-10:
                        raise ValueError('Paired intercept identity failed')
                    output.append(dict(protocol=protocol, field_index=field_index, field_offset=FIELD_OFFSETS[field_index], h=selected[0]['h'], model='free_log' if kappa is None else 'spectrum_fixed', extra_power=extra, L_min=lower, L_max=26, C_static=bs[0], C_pulse_real=bp[0].real, C_pulse_imag=bp[0].imag, pulse_static_intercept_shift=shift, static_CFT_error=bs[0] - 0.5, pulse_real_CFT_error=bp[0].real - 0.5, static_within_1e_minus5=abs(bs[0] - 0.5) <= 1e-05, pulse_real_within_1e_minus5=abs(bp[0].real - 0.5) <= 1e-05, intercept_l1_weight=np.sum(abs(weights)), condition_scaled=condition, residual_dof=len(l) - design.shape[1], static_fit_max_residual=max(abs(design @ bs - static[keep])), pulse_fit_max_complex_residual=max(abs(design @ bp - pulse[keep]))))
        return output

    def calculate():
        return pd.DataFrame(_paired_fits(_compute_series(), 'N768_A0.01'))
    return _Namespace(**locals())
_unit_st_49_calc = _define_st_49_calc()

# Original implementation: st_50_calc.py
def _define_st_50_calc():
    import sys
    sys.dont_write_bytecode = True
    from pathlib import Path
    import numpy as np
    import pandas as pd
    _compute_series = _unit_st_49_calc._compute_series
    _paired_fits = _unit_st_49_calc._paired_fits
    _spectral_calibration = _unit_st_49_calc._spectral_calibration
    make_orbits = _unit_st_49_calc.make_orbits
    projected_model = _unit_st_49_calc.projected_model
    finite_pulse = _unit_st_49_calc.finite_pulse
    WORKING_FIELD = _unit_st_49_calc.WORKING_FIELD
    RNG_SEED = _unit_st_49_calc.RNG_SEED
    OUTPUT = Path(__file__).with_name('st_50.csv')
    CONTROL_OUTPUT = Path(__file__).with_name('st_50_controls.csv')
    PROTOCOLS = ((768, 0.01), (1536, 0.01), (1536, 0.005))

    def calculate():
        all_rows = _compute_series(PROTOCOLS)
        nominal = [r for r in all_rows if r['cycles'] == 768 and r['area'] == 0.01]
        kappa = _spectral_calibration(nominal)
        output = []
        for cycles, area in PROTOCOLS:
            rows = [r for r in all_rows if r['cycles'] == cycles and r['area'] == area]
            label = f'N{cycles}_A{area:g}'
            output.extend(_paired_fits(rows, label, kappa=kappa))
            if cycles != 768:
                output.extend(_paired_fits(rows, label))
        high = [r for r in all_rows if r['cycles'] == 1536 and r['area'] == 0.01]
        low = [r for r in all_rows if r['cycles'] == 1536 and r['area'] == 0.005]
        rows = []
        for h, l in zip(high, low):
            if (h['L'], h['field_index']) != (l['L'], l['field_index']):
                raise ValueError('Mismatched weak-drive comparison')
            value = (4 * complex(l['C_real'], l['C_imag']) - complex(h['C_real'], h['C_imag'])) / 3
            rows.append(dict(l, C_real=value.real, C_imag=value.imag))
        output.extend(_paired_fits(rows, 'N1536_zero_area'))
        output.extend(_paired_fits(rows, 'N1536_zero_area', kappa=kappa))
        return pd.DataFrame(output)

    def calculate_controls():
        output = []
        for length in (6, 26):
            orbits = make_orbits(length)
            baseline = None
            for retained, resolutions in ((64, (128, 256)), (96, (128,))):
                if length == 6 and retained == 96:
                    continue
                energy, spin, readout, static = projected_model(length, 0.05, WORKING_FIELD, orbits, np.random.default_rng(RNG_SEED), states_per_parity=retained)
                args = (energy, spin, readout, static['gap_sigma'], static['gap_epsilon'], static['M_sigma'], static['M_epsilon'])
                for steps in resolutions:
                    result = finite_pulse(*args, measure_cycles=1536, nominal_area=0.005, steps_per_cycle=steps)
                    value = complex(result['C_real'], result['C_imag'])
                    if retained == 64 and steps == 128:
                        baseline = value
                        continue
                    difference = value - baseline
                    output.append(dict(L=length, states_per_parity=retained, steps_per_cycle=steps, N=1536, area=0.005, C_real=value.real, C_imag=value.imag, difference_real=difference.real, difference_imag=difference.imag, difference_complex=abs(difference)))
        return pd.DataFrame(output)
    return _Namespace(**locals())
_unit_st_50_calc = _define_st_50_calc()

def paired_results():
    protocols=_unit_st_50_calc.PROTOCOLS
    raw=_unit_st_49_calc._compute_series(protocols)
    nominal=[r for r in raw if r['cycles']==768 and r['area']==.01]
    kappa=_unit_st_49_calc._spectral_calibration(nominal)
    fits=[]
    for cycles,area in protocols:
        selected=[r for r in raw if r['cycles']==cycles and r['area']==area]
        label=f'N{cycles}_A{area:g}'
        fits.extend(_unit_st_49_calc._paired_fits(selected,label))
        fits.extend(_unit_st_49_calc._paired_fits(selected,label,kappa=kappa))
    high=[r for r in raw if r['cycles']==1536 and r['area']==.01]
    low=[r for r in raw if r['cycles']==1536 and r['area']==.005]
    zero=[]
    for high_row,low_row in zip(high,low):
        if (high_row['L'],high_row['field_index'])!=(low_row['L'],low_row['field_index']):
            raise ValueError('Mismatched two-area size/field pair')
        value=(4*complex(low_row['C_real'],low_row['C_imag'])
               -complex(high_row['C_real'],high_row['C_imag']))/3
        zero.append(dict(low_row,C_real=value.real,C_imag=value.imag))
    fits.extend(_unit_st_49_calc._paired_fits(zero,'N1536_zero_area'))
    fits.extend(_unit_st_49_calc._paired_fits(zero,'N1536_zero_area',kappa=kappa))
    return pd.DataFrame(fits)

def calculate():
    pairs=paired_results()
    summaries=[]
    protocols=(('N768_A0.01',768,.01),('N1536_A0.01',1536,.01),
               ('N1536_A0.005',1536,.005),('N1536_zero_area',1536,0.))
    for protocol,cycles,area in protocols:
        for model in ('free_log','spectrum_fixed'):
            group=pairs[(pairs.protocol==protocol)&(pairs.model==model)]
            if len(group)!=45:raise ValueError('Expected all 45 paired windows')
            summaries.append(dict(record_type='table',protocol=protocol,model=model,
                N=cycles,area=area,area_label='zero_area' if area==0 else f'{area:g}',
                pass_count=int((group.pulse_real_CFT_error.abs()<=1e-5).sum()),
                total_fit_count=len(group),E_CFT=float(group.pulse_real_CFT_error.abs().max()),
                E_pair=float(group.pulse_static_intercept_shift.abs().max()),
                max_abs_imaginary_intercept=float(group.C_pulse_imag.abs().max())))
    pairs.insert(0,'record_type','paired')
    return pd.concat([pd.DataFrame(summaries),pairs],ignore_index=True)

OUTPUT=Path(__file__).with_name('st_15.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
