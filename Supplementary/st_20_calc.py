"""Table S20: free continuum envelopes and every underlying free-intercept fit.
Self-contained calculation: all project-specific functions are included below.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as _Namespace
import numpy as np
import pandas as pd

# Original implementation: linear_calibration_calc.py
def _define_linear_calibration_calc():
    import sys
    sys.dont_write_bytecode = True
    from pathlib import Path
    import csv
    import json
    import numpy as np
    from scipy.optimize import least_squares
    BACKGROUND_DEGREE = 4
    SPECTRAL_POINTS = 2001
    WIDTH_FRACTION = 0.08
    BROADENING_FRACTION = 0.002

    def absorption_spectrum(energy, ground_column, omega, eta):
        energy = np.asarray(energy, float) - float(energy[0])
        weights = np.abs(np.asarray(ground_column)[1:]) ** 2
        return eta / np.pi / ((np.asarray(omega)[:, None] - energy[None, 1:]) ** 2 + eta ** 2) @ weights

    def simulated_peak_scan(energy, ground_column, target_gap):
        center = float(f'{target_gap:.3g}')
        halfwidth = WIDTH_FRACTION * center
        eta = BROADENING_FRACTION * center
        omega = np.linspace(center - halfwidth, center + halfwidth, SPECTRAL_POINTS)
        return dict(omega=omega, spectrum=absorption_spectrum(energy, ground_column, omega, eta), eta=np.array(eta))

    def fit_peak(omega, spectrum, eta, degree=BACKGROUND_DEGREE):
        omega = np.asarray(omega, float)
        spectrum = np.asarray(spectrum, float)
        eta = float(eta)
        if omega.ndim != 1 or spectrum.shape != omega.shape or (not np.all(np.isfinite(spectrum))):
            raise ValueError('Invalid sampled spectrum')
        center = float(omega[np.argmax(spectrum)])
        halfwidth = (omega[-1] - omega[0]) / 2
        scale = float(np.max(np.abs(spectrum)))
        if scale <= 0:
            raise ValueError('Empty spectrum')
        u = (omega - center) / eta
        v = (omega - center) / halfwidth
        y = spectrum / scale
        polynomial = np.column_stack([v ** p for p in range(degree + 1)])

        def model(p):
            return p[0] / (1 + (u - p[1]) ** 2) + polynomial @ p[2:]

        def jac(p):
            q = u - p[1]
            den = 1 + q * q
            return np.column_stack([1 / den, 2 * p[0] * q / den ** 2, polynomial])
        p0 = np.r_[max(float(y.max() - np.median(y)), 1e-05), 0, np.zeros(degree + 1)]
        p0[2] = np.median(y)
        lower = np.r_[0, -halfwidth / (2 * eta), np.full(degree + 1, -np.inf)]
        upper = np.r_[np.inf, halfwidth / (2 * eta), np.full(degree + 1, np.inf)]
        fit = least_squares(lambda p: model(p) - y, p0, jac=jac, bounds=(lower, upper), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=1000)
        if not fit.success:
            raise RuntimeError(fit.message)
        weight = float(fit.x[0] * scale * np.pi * eta)
        return dict(gap=float(center + fit.x[1] * eta), weight=weight, amplitude=float(np.sqrt(weight)), relative_rms=float(np.linalg.norm(model(fit.x) - y) / np.linalg.norm(y)), fit_cost=float(fit.cost), evaluations=int(fit.nfev), eta=eta, background_degree=degree)

    def signed_ground_amplitudes(scans):
        fitted = {key: fit_peak(**value) for key, value in scans.items()}
        product = (fitted['plus']['weight'] - fitted['minus']['weight']) / 4
        first = fitted['first']['amplitude']
        second = np.sign(product) * fitted['second']['amplitude']
        return (first, second, dict(fits=fitted, cross_weight=float(product), cross_consistency=float(product - first * second)))

    def calibrate_mixed_model(model):
        """Simulate linear measurements, then calibrate only from sampled spectra.

 The model is used by the spectrum simulator. The fit and sign-recovery
 interfaces accept sampled spectra only; no excited-to-excited link enters.
 The phase convention makes the fitted Q-prime ground amplitude positive.
 """
        meta = model.get('metadata')
        if meta is None:
            meta = json.loads(str(model['metadata_json']))
        E = np.asarray(model['energy'])
        z = model['O_sigma']
        q = model['O_epsilon']
        a = model['O_aux']
        idx = meta['indices']
        scans = {}

        def measured(name, op, gap):
            scan = simulated_peak_scan(E, op[:, 0], gap)
            scans[name] = scan
            return fit_peak(**scan)
        fs = measured('sigma', z, E[idx['sigma']])
        fe = measured('epsilon', q, E[idx['epsilon']])
        beta_scans = {name: simulated_peak_scan(E, op[:, 0], E[idx['sigma']]) for name, op in [('first', z), ('second', a), ('plus', z + a), ('minus', z - a)]}
        mz, ma, beta_audit = signed_ground_amplitudes(beta_scans)
        beta = ma / mz
        qp = beta * z - a
        fp = measured('prime_readout', qp, E[idx['sigma_prime']])
        sign_scans = {name: simulated_peak_scan(E, op[:, 0], E[idx['sigma_prime']]) for name, op in [('first', qp), ('second', z), ('plus', qp + z), ('minus', qp - z)]}
        _, mzprime, sign_audit = signed_ground_amplitudes(sign_scans)
        return dict(beta=float(beta), M_readout_bare_signed=float(mzprime), primary=dict(gap_intermediate=fs['gap'], gap_output=fe['gap'], M_first=fs['amplitude'], M_middle=fs['amplitude'], M_readout=fe['amplitude']), epsilon_first=dict(gap_intermediate=fe['gap'], gap_output=fp['gap'], M_first=fe['amplitude'], M_middle=fs['amplitude'], M_readout=fp['amplitude']), sigma_first=dict(gap_intermediate=fs['gap'], gap_output=fp['gap'], M_first=fs['amplitude'], M_middle=fe['amplitude'], M_readout=fp['amplitude']), fits=dict(sigma=fs, epsilon=fe, prime_readout=fp), sign_audit=dict(beta=beta_audit, prime=sign_audit))
    return _Namespace(**locals())
_unit_linear_calibration_calc = _define_linear_calibration_calc()

# Original implementation: tci_model_calc.py
def _define_tci_model_calc():
    from math import gamma
    import sys
    sys.dont_write_bytecode = True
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
    LAMBDA_I = 1.0
    G_TCI = 0.856
    STATES_PER_PARITY = 96
    EIGEN_TOLERANCE = 1e-11
    RNG_SEED = 2718
    MEASURE_CYCLES = 96
    RAMP_CYCLES = 6
    STEPS_PER_CYCLE = 256
    NOMINAL_AREA = 0.005
    ETA = 0.002
    LAURENT_OFFSETS = range(-4, 5)
    LAURENT_DEGREE = 4
    C_CFT = np.sqrt(gamma(4 / 5) * gamma(2 / 5) ** 3 / (gamma(1 / 5) * gamma(3 / 5) ** 3))
    ORBIT_BATCH = 1 << 20
    ROW_BATCH = 1 << 15
    PROJECTION_COLUMNS = 16

    def rotate(words, shift, length, mask):
        return words << shift & mask | words >> length - shift

    def make_orbits(length):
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
        lookup[words] = labels
        shifted = words
        for shift in range(1, length):
            shifted = rotate(shifted, 1, length, mask)
            period[(period == length) & (shifted == words)] = shift
            self_complement |= shifted == mask ^ words
            complemented = shifted >= half
            key = np.where(complemented, mask ^ shifted, shifted)
            lookup[key] = np.where(complemented, -labels, labels)
        orbit_size = np.where(self_complement, period, 2 * period)
        odd_allowed = ~self_complement
        d1 = length - 2 * np.bitwise_count(words ^ rotate(words, 1, length, mask)).astype(int)
        magnetization = (length - 2 * np.bitwise_count(words).astype(int)) / length
        return (words, lookup, orbit_size, odd_allowed, d1, magnetization)

    def symmetry_block(length, orbits, parity, g=G_TCI):
        words, lookup, orbit_size, odd_allowed, d1, _ = orbits
        half = 1 << length - 1
        mask = 2 * half - 1
        active = np.arange(len(words), dtype=np.int32)
        if parity == -1:
            active = active[odd_allowed]
        dimension = len(active)
        sector_index = np.full(len(words), -1, dtype=np.int32)
        sector_index[active] = np.arange(dimension, dtype=np.int32)
        sites = np.arange(length, dtype=np.int32)
        flips = np.uint32(1) << sites.astype(np.uint32)
        columns = np.empty((dimension, length + 1), dtype=np.int32)
        h_values = np.empty(columns.shape, dtype=np.float64)
        q_values = np.empty(columns.shape, dtype=np.float64)
        for start in range(0, dimension, ROW_BATCH):
            stop = min(start + ROW_BATCH, dimension)
            source = active[start:stop]
            states = words[source, None]
            flipped = states ^ flips
            complemented = flipped >= half
            labels = lookup[np.where(complemented, mask ^ flipped, flipped)]
            target = np.abs(labels) - 1
            col = sector_index[target]
            normalization = np.sqrt(orbit_size[source, None] / orbit_size[target])
            if parity == -1:
                normalization[(labels < 0) != complemented] *= -1
                normalization[col < 0] = 0
                col[col < 0] = 0
            right_pair = (states >> (sites + 1) % length ^ states >> (sites + 2) % length) & 1
            left_pair = (states >> (sites - 2) % length ^ states >> (sites - 1) % length) & 1
            dressing = 2 - 2 * (right_pair.astype(int) + left_pair.astype(int))
            columns[start:stop, :-1] = col
            columns[start:stop, -1] = np.arange(start, stop)
            h_values[start:stop, :-1] = LAMBDA_I * (-2 + g * dressing) * normalization
            h_values[start:stop, -1] = -2 * LAMBDA_I * d1[source]
            q_values[start:stop, :-1] = -normalization / length
            q_values[start:stop, -1] = d1[source] / length
        offsets = (length + 1) * np.arange(dimension + 1, dtype=np.int32)
        shape = (dimension, dimension)
        hamiltonian = csr_matrix((h_values.ravel(), columns.ravel(), offsets), shape=shape)
        readout = csr_matrix((q_values.ravel(), columns.ravel(), offsets), shape=shape)
        return (hamiltonian, readout)

    def low_states(matrix, rng, states=STATES_PER_PARITY):
        dimension = matrix.shape[0]
        if dimension <= states:
            energy, vectors = np.linalg.eigh(matrix.toarray())
        else:
            energy, vectors = eigsh(matrix, k=states, which='SA', tol=EIGEN_TOLERANCE, ncv=min(dimension, max(32, 2 * states + 1)), v0=rng.standard_normal(dimension))
            order = np.argsort(energy)
            energy, vectors = (energy[order], vectors[:, order])
        residual = max((np.linalg.norm(matrix @ vectors[:, i] - energy[i] * vectors[:, i]) for i in range(len(energy))))
        if not np.isfinite(residual) or residual > 1e-07:
            raise ValueError(f'Invalid eigensolution: maximum residual {residual}')
        return (energy, vectors, residual)

    def project_readout(operator, vectors):
        retained = vectors.shape[1]
        projected = np.empty((retained, retained))
        for start in range(0, retained, PROJECTION_COLUMNS):
            stop = min(start + PROJECTION_COLUMNS, retained)
            projected[:, start:stop] = vectors.T @ (operator @ vectors[:, start:stop])
        return projected

    def projected_model(length, orbits, rng, *, g=G_TCI, states=STATES_PER_PARITY, project_extra=None):
        even_h, even_q = symmetry_block(length, orbits, 1, g)
        dimension_even = even_h.shape[0]
        even_e, even_v, residual_even = low_states(even_h, rng, states)
        del even_h
        qe = project_readout(even_q, even_v)
        del even_q
        odd_h, odd_q = symmetry_block(length, orbits, -1, g)
        dimension_odd = odd_h.shape[0]
        odd_e, odd_v, residual_odd = low_states(odd_h, rng, states)
        del odd_h
        qo = project_readout(odd_q, odd_v)
        del odd_q
        _, _, _, odd_allowed, _, magnetization = orbits
        odd_rows = np.flatnonzero(odd_allowed)
        bridge = np.zeros((len(even_e), len(odd_e)))
        for start in range(0, len(odd_rows), ROW_BATCH):
            stop = min(start + ROW_BATCH, len(odd_rows))
            rows = odd_rows[start:stop]
            bridge += even_v[rows].T @ (magnetization[rows, None] * odd_v[start:stop])
        extra = None if project_extra is None else project_extra(length, orbits, even_v, odd_v)
        del even_v, odd_v
        sigma_index = int(np.argmax(abs(bridge[0]) ** 2))
        epsilon_index = 1 + int(np.argmax(abs(qe[1:, 0]) ** 2))
        sign_even = np.ones(len(even_e))
        sign_odd = np.ones(len(odd_e))
        sign_even[epsilon_index] = np.sign(qe[epsilon_index, 0])
        sign_odd[sigma_index] = np.sign(bridge[0, sigma_index])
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
        gap_sigma = energy[ne + sigma_index]
        gap_epsilon = energy[epsilon_index]
        m_sigma = bridge[0, sigma_index]
        m_epsilon = qe[epsilon_index, 0]
        if not (0 < gap_sigma < gap_epsilon and m_sigma > 0 and (m_epsilon > 0)):
            raise ValueError(f'Invalid target transitions at L={length}')
        static = dict(ground_energy=even_e[0], gap_sigma=gap_sigma, gap_epsilon=gap_epsilon, gap_ratio=gap_epsilon / gap_sigma, M_sigma=m_sigma, M_epsilon=m_epsilon, sigma_index_odd=sigma_index, epsilon_index_even=epsilon_index, B_epsilon_sigma=bridge[epsilon_index, sigma_index], C_direct=bridge[epsilon_index, sigma_index] / m_sigma, dimension_even=dimension_even, dimension_odd=dimension_odd, retained_even=ne, retained_odd=no, full_q0=int(ne == dimension_even and no == dimension_odd), spectral_cutoff_even=energy[ne - 1], spectral_cutoff_odd=energy[-1], eigen_residual=max(residual_even, residual_odd))
        if extra is not None:
            return (energy, spin, readout, static, extra * sign_even[:, None] * sign_odd[None, :])
        return (energy, spin, readout, static)

    def pulse_derivative(state, reference, phase, field, first_phase, second_phase, spin, m_sigma):
        derivative = -1j * field * phase.conj()[:, None] * (spin @ (phase[:, None] * state))
        reference_derivative = np.empty_like(reference)
        reference_derivative[0] = -1j * m_sigma * field * first_phase
        reference_derivative[1] = -1j * m_sigma * field * second_phase * reference[0]
        return (derivative, reference_derivative)

    def finite_pulse(energy, spin, readout, gap_sigma, gap_epsilon, m_sigma, m_epsilon, *, steps_per_cycle=STEPS_PER_CYCLE, cycles=MEASURE_CYCLES, ramp_cycles=RAMP_CYCLES, area=NOMINAL_AREA):
        period = 2 * np.pi / gap_epsilon
        dt = period / steps_per_cycle
        ramp_time = ramp_cycles * period
        measure_time = cycles * period
        total_time = ramp_time + measure_time
        drive_amplitude = area / total_time
        nsteps = (ramp_cycles + cycles) * steps_per_cycle
        first_sample = ramp_cycles * steps_per_cycle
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
            if step == nsteps:
                break
            k1, r1 = pulse_derivative(state, reference, phases[index], fields[index], first_phases[index], second_phases[index], spin, m_sigma)
            k2, r2 = pulse_derivative(state + dt * k1 / 2, reference + dt * r1 / 2, phases[index + 1], fields[index + 1], first_phases[index + 1], second_phases[index + 1], spin, m_sigma)
            k3, r3 = pulse_derivative(state + dt * k2 / 2, reference + dt * r2 / 2, phases[index + 1], fields[index + 1], first_phases[index + 1], second_phases[index + 1], spin, m_sigma)
            k4, r4 = pulse_derivative(state + dt * k3, reference + dt * r3, phases[index + 2], fields[index + 2], first_phases[index + 2], second_phases[index + 2], spin, m_sigma)
            state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            reference += dt * (r1 + 2 * r2 + 2 * r3 + r4) / 6
            norms = np.sum(abs(state) ** 2, axis=0)
            if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
                raise FloatingPointError('Invalid pulse-state norm')
            max_norm_error = max(max_norm_error, float(np.max(abs(norms - 1))))
            state /= np.sqrt(norms)
        weights = np.array([1.0, -1.0, -1.0, 1.0]) / 4
        signal = 2 * dt / measure_time * (signal_sum @ weights)
        kernel = 2 * dt / measure_time * (reference_sum @ weights)
        if abs(kernel) < 1e-18 or max_norm_error > 1e-07:
            raise ValueError(f'Invalid pulse: |kernel|={abs(kernel)}, norm error={max_norm_error}')
        coefficient = signal / kernel
        if not np.all(np.isfinite([signal, kernel, coefficient])):
            raise ValueError('Nonfinite finite-pulse result')
        return dict(C_real=coefficient.real, C_imag=coefficient.imag, S_real=signal.real, S_imag=signal.imag, K_real=kernel.real, K_imag=kernel.imag, max_norm_error=max_norm_error, lambda_value=drive_amplitude, dt=dt, T_ramp=ramp_time, T_measure=measure_time, T_total=total_time, resolution=2 * np.pi / measure_time, actual_envelope_area=drive_amplitude * (measure_time + ramp_time / 2))

    def scaled_lstsq(design, values):
        norms = np.linalg.norm(design, axis=0)
        coefficients, _, rank, _ = np.linalg.lstsq(design / norms, values, rcond=None)
        if rank != design.shape[1]:
            raise np.linalg.LinAlgError('Rank-deficient fit design')
        coefficients /= norms
        if not np.all(np.isfinite(coefficients)):
            raise FloatingPointError('Nonfinite fit coefficients')
        return coefficients

    def frequency_residue(energy, spin, readout, ne, gap_sigma, gap_epsilon, m_sigma, m_epsilon):
        ee = energy[:ne]
        eo = energy[ne:]
        cross = spin[:ne, ne:]
        qe = readout[:ne, :ne]
        qo = readout[ne:, ne:]
        numerator1 = qe[0, :, None] * cross * cross[0, None, :]
        numerator2 = cross[0, :, None] * qo * cross[0, None, :]
        numerator4 = cross[0, :, None] * cross.T * qe[None, :, 0]
        rows, response = ([], [])
        for x in LAURENT_OFFSETS:
            for y in LAURENT_OFFSETS:
                delta1, delta_sum = (x * ETA, y * ETA)
                omega1, omega_sum = (gap_sigma + delta1, gap_epsilon + delta_sum)
                omega2 = omega_sum - omega1
                value = 0j
                for omega_first in (omega1, omega2):
                    odd_transition = omega_sum + eo[:, None] - eo[None, :] + 1j * ETA
                    value += np.sum(numerator1 / ((omega_sum - ee[:, None] + 1j * ETA) * (omega_first - eo[None, :] + 1j * ETA)))
                    value -= np.sum(numerator2 / (odd_transition * (omega_first - eo[None, :] + 1j * ETA)))
                    value -= np.sum(numerator2 / (odd_transition * (omega_first + eo[:, None] + 1j * ETA)))
                    value += np.sum(numerator4 / ((omega_sum + ee[None, :] + 1j * ETA) * (omega_first + eo[:, None] + 1j * ETA)))
                d1, ds = (delta1 + 1j * ETA, delta_sum + 1j * ETA)
                row = [1 / (d1 * ds)]
                row += [delta_sum ** q / d1 for q in range(LAURENT_DEGREE + 1)]
                row += [delta1 ** p / ds for p in range(LAURENT_DEGREE + 1)]
                row += [delta1 ** p * delta_sum ** (degree - p) for degree in range(LAURENT_DEGREE + 1) for p in range(degree + 1)]
                rows.append(row)
                response.append(value)
        design, response = (np.asarray(rows), np.asarray(response))
        coefficients = scaled_lstsq(design, response)
        coefficient = coefficients[0] / (m_epsilon * m_sigma ** 2)
        relative_rms = np.linalg.norm(design @ coefficients - response) / np.linalg.norm(response)
        return dict(C_frequency_real=coefficient.real, C_frequency_imag=coefficient.imag, residue_real=coefficients[0].real, residue_imag=coefficients[0].imag, frequency_fit_relative_rms=relative_rms)

    def project_xz(length, orbits, even_v, odd_v):
        words, lookup, orbit_size, odd_allowed, _, _ = orbits
        half = 1 << length - 1
        mask = 2 * half - 1
        odd_index = np.full(len(words), -1, dtype=np.int32)
        odd_index[odd_allowed] = np.arange(odd_v.shape[0], dtype=np.int32)
        sites = np.arange(length, dtype=np.uint32)
        flips = np.uint32(1) << sites
        left = (sites + length - 1) % length
        right = (sites + 1) % length
        links = np.zeros((even_v.shape[1], odd_v.shape[1]))
        for start in range(0, len(words), ROW_BATCH):
            stop = min(start + ROW_BATCH, len(words))
            source = words[start:stop, None]
            flipped = source ^ flips
            complemented = flipped >= half
            labels = lookup[np.where(complemented, mask ^ flipped, flipped)]
            target = abs(labels) - 1
            col = odd_index[target]
            norm = np.sqrt(orbit_size[start:stop, None] / orbit_size[target])
            norm[(labels < 0) != complemented] *= -1
            norm[col < 0] = 0
            col[col < 0] = 0
            neighbors = (source >> left & 1) + (source >> right & 1)
            weights = (2.0 - 2.0 * neighbors) * norm / length
            offsets = length * np.arange(stop - start + 1, dtype=np.int32)
            block = csr_matrix((weights.ravel(), col.ravel(), offsets), shape=(stop - start, odd_v.shape[0]))
            links += even_v[start:stop].T @ (block @ odd_v)
        return links

    def project_zzz(length, orbits, even_v, odd_v):
        words, _, _, odd_allowed, _, _ = orbits
        mask = (1 << length) - 1
        products = words ^ rotate(words, 1, length, mask) ^ rotate(words, 2, length, mask)
        diagonal = (length - 2 * np.bitwise_count(products).astype(int)) / length
        return even_v[odd_allowed].T @ (diagonal[odd_allowed, None] * odd_v)

    def build_model(length, g=G_TCI, states=STATES_PER_PARITY, auxiliary=None):
        project = {None: None, 'XZ': project_xz, 'ZZZ': project_zzz}[auxiliary]
        return projected_model(length, make_orbits(length), np.random.default_rng(RNG_SEED), g=g, states=states, project_extra=project)

    def probe_transitions(length, operator='XZ', g=G_TCI, states=8):
        energy, spin, readout, static, aux = build_model(length, g, states, operator)
        ne = static['retained_even']
        sigma, epsilon = (static['sigma_index_odd'], static['epsilon_index_even'])
        secondary = 1
        if sigma != 0 or static['retained_odd'] <= secondary:
            raise ValueError('The two lowest odd branches are required for probe calibration')
        secondary_sign = np.sign(spin[0, ne + secondary].real)
        return dict(L=length, g=g, gap_sigma=static['gap_sigma'], gap_epsilon=static['gap_epsilon'], sigma_prime_gap=energy[ne + secondary], m_z_sigma=spin[0, ne + sigma].real, m_z_sigma_prime=secondary_sign * spin[0, ne + secondary].real, m_xz_sigma=aux[0, sigma], m_xz_sigma_prime=secondary_sign * aux[0, secondary], middle_z=spin[epsilon, ne + sigma].real, middle_aux=aux[epsilon, sigma])

    def probe_calibration(length=18, operator='XZ', g=G_TCI, states=8):
        row = probe_transitions(length, operator, g, states)
        if abs(row['m_xz_sigma_prime']) < 1e-14:
            raise ValueError('The auxiliary probe cannot cancel the secondary transition')
        return -row['m_z_sigma_prime'] / row['m_xz_sigma_prime']

    def reference_series(lengths=range(6, 27, 2), g=G_TCI, states=96, cycles=96, ramp=6, area=0.005, steps=256):
        rows = []
        for length in lengths:
            energy, spin, readout, static = build_model(length, g, states)
            pulse = finite_pulse(energy, spin, readout, static['gap_sigma'], static['gap_epsilon'], static['M_sigma'], static['M_epsilon'], steps_per_cycle=steps, cycles=cycles, ramp_cycles=ramp, area=area)
            frequency = frequency_residue(energy, spin, readout, static['retained_even'], static['gap_sigma'], static['gap_epsilon'], static['M_sigma'], static['M_epsilon'])
            rows.append(dict(L=length, g=g, **static, **pulse, **frequency))
        return pd.DataFrame(rows)

    def derivative(state, reference, phase, field, first_phase, second_phase, spin, m_sigma):
        multiplier = -1j * phase.conj()[:, None] * field
        derivative_state = np.empty_like(state)
        derivative_state[0] = multiplier * (spin @ (phase[:, None] * state[0]))
        derivative_state[1] = multiplier * spin[:, 0, None]
        derivative_state[2] = multiplier * (spin @ (phase[:, None] * state[1]))
        derivative_reference = np.empty_like(reference)
        derivative_reference[0] = -1j * m_sigma * field * first_phase
        derivative_reference[1] = -1j * m_sigma * field * second_phase * reference[0]
        return (derivative_state, derivative_reference)

    def propagate(energy, spin, readout, gap_sigma, gap_epsilon, m_sigma, m_epsilon, cycles, ramp_cycles, area, steps):
        if cycles <= 0 or ramp_cycles < 0 or steps < 16 or (area <= 0):
            raise ValueError('Invalid pulse duration, grid or area')
        period = 2 * np.pi / gap_epsilon
        dt = period / steps
        ramp_time = ramp_cycles * period
        measure_time = cycles * period
        total_time = ramp_time + measure_time
        amplitude = area / total_time
        nsteps = (ramp_cycles + cycles) * steps
        first_sample = ramp_cycles * steps
        times = np.arange(2 * nsteps + 1) * (dt / 2)
        envelope = np.ones_like(times)
        ramp = times < ramp_time
        envelope[ramp] = np.sin(np.pi * times[ramp] / (2 * ramp_time)) ** 2
        sign1 = np.array([1.0, -1.0, 1.0, -1.0])
        sign2 = np.array([1.0, 1.0, -1.0, -1.0])
        fields = amplitude * envelope[:, None] * (np.cos(gap_sigma * times)[:, None] * sign1 + np.cos((gap_epsilon - gap_sigma) * times)[:, None] * sign2)
        phases = np.exp(-1j * times[:, None] * energy)
        first_phases = np.exp(1j * gap_sigma * times)
        second_phases = np.exp(1j * (gap_epsilon - gap_sigma) * times)
        lock_phases = np.exp(-1j * gap_epsilon * times[::2])
        state = np.zeros((3, len(energy), 4), dtype=np.complex128)
        state[0, 0] = 1
        reference = np.zeros((2, 4), dtype=np.complex128)
        locks = np.zeros((4, 4), dtype=np.complex128)
        max_norm_error = 0.0
        max_second_norm_error = 0.0
        for step in range(nsteps + 1):
            index = 2 * step
            if step >= first_sample:
                full, first, second = phases[index, :, None] * state
                full_readout = np.sum(full.conj() * (readout @ full), axis=0).real
                second_interference = 2 * (readout[0] @ second).real
                second_first_squared = np.sum(first.conj() * (readout @ first), axis=0).real
                reference_readout = 2 * m_epsilon * (reference[1] * lock_phases[step]).real
                weight = 0.5 if step in (first_sample, nsteps) else 1.0
                locks += weight * lock_phases[step] * np.stack((full_readout, second_interference, second_first_squared, reference_readout))
            if step == nsteps:
                break
            k1, r1 = derivative(state, reference, phases[index], fields[index], first_phases[index], second_phases[index], spin, m_sigma)
            k2, r2 = derivative(state + dt * k1 / 2, reference + dt * r1 / 2, phases[index + 1], fields[index + 1], first_phases[index + 1], second_phases[index + 1], spin, m_sigma)
            k3, r3 = derivative(state + dt * k2 / 2, reference + dt * r2 / 2, phases[index + 1], fields[index + 1], first_phases[index + 1], second_phases[index + 1], spin, m_sigma)
            k4, r4 = derivative(state + dt * k3, reference + dt * r3, phases[index + 2], fields[index + 2], first_phases[index + 2], second_phases[index + 2], spin, m_sigma)
            state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            reference += dt * (r1 + 2 * r2 + 2 * r3 + r4) / 6
            norms = np.sum(abs(state[0]) ** 2, axis=0)
            if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
                raise FloatingPointError('Invalid full evolution norm')
            max_norm_error = max(max_norm_error, float(max(abs(norms - 1))))
            state[0] /= np.sqrt(norms)
            second_norm = 2 * state[2, 0].real + np.sum(abs(state[1]) ** 2, axis=0)
            max_second_norm_error = max(max_second_norm_error, float(max(abs(second_norm))))
        weights = np.array([1.0, -1.0, -1.0, 1.0]) / 4
        signals = 2 * dt / measure_time * (locks @ weights)
        if not np.all(np.isfinite(signals)) or abs(signals[-1]) < 1e-18:
            raise ValueError('Invalid phase-cycled signals or reference kernel')
        if max_norm_error > 1e-07 or max_second_norm_error > 1e-10:
            raise ValueError(f'Invalid norms: max_norm_error={max_norm_error!r}, max_second_norm_error={max_second_norm_error!r}')
        return (signals, dict(dt=dt, T_ramp=ramp_time, T_measure=measure_time, T_total=total_time, lambda_value=amplitude, actual_envelope_area=amplitude * (measure_time + ramp_time / 2), resolution=2 * np.pi / measure_time, max_norm_error=max_norm_error, max_second_order_norm_error=max_second_norm_error))

    def paired_series(lengths=range(6, 27, 2), g=G_TCI, states=96, cycles=384, ramp=6, area=0.0025, steps=256, calibration_length=18):
        alpha = probe_calibration(calibration_length, g=g)
        rows = []
        for length in lengths:
            energy, bare, readout, static, aux = build_model(length, g, states, 'XZ')
            ne = static['retained_even']
            sigma = ne + static['sigma_index_odd']
            epsilon = static['epsilon_index_even']
            improved = bare.copy()
            improved[:ne, ne:] += alpha * aux
            improved[ne:, :ne] = improved[:ne, ne:].T
            for name, spin in (('bare', bare), ('improved', improved)):
                m_sigma = spin[0, sigma].real
                middle = spin[epsilon, sigma].real
                if m_sigma <= 0:
                    raise ValueError('Nonpositive phase-fixed target calibration')
                signals, metadata = propagate(energy, spin, readout, static['gap_sigma'], static['gap_epsilon'], m_sigma, static['M_epsilon'], cycles, ramp, area, steps)
                full, interference, first_squared, kernel = signals
                second = interference + first_squared
                direct = middle / m_sigma
                coefficient = full / kernel
                background = second / kernel - direct
                higher = (full - second) / kernel
                if abs(coefficient - direct - background - higher) > 1e-12:
                    raise ValueError('Full response and perturbative decomposition disagree')
                row = dict(L=length, g=g, probe=name, cycles=cycles, ramp_cycles=ramp, nominal_area=area, steps_per_cycle=steps, alpha=alpha, retained_even=ne, retained_odd=static['retained_odd'], gap_sigma=static['gap_sigma'], gap_epsilon=static['gap_epsilon'], M_sigma=m_sigma, M_epsilon=static['M_epsilon'], B_epsilon_sigma=middle, C_direct=direct, **metadata)
                for key, value in (('S_full', full), ('S_second', second), ('K', kernel), ('full', coefficient), ('background', background), ('higher', higher)):
                    row[key + '_real'], row[key + '_imag'] = (value.real, value.imag)
                rows.append(row)
        return pd.DataFrame(rows)
    return _Namespace(**locals())
_unit_tci_model_calc = _define_tci_model_calc()

# Original implementation: mixed_model_calc.py
def _define_mixed_model_calc():
    import csv
    import json
    import sys
    import time
    from pathlib import Path
    sys.dont_write_bytecode = True
    import numpy as np
    HERE = Path(__file__).resolve().parent
    PHASE_SHIFTS = np.array(((0.0, 0.0), (np.pi, 0.0), (0.0, np.pi), (np.pi, np.pi)))
    PHASE_SIGNS = np.array((1.0, -1.0, -1.0, 1.0)) / 4
    CALIBRATION_KEYS = {'gap_intermediate', 'gap_output', 'M_first', 'M_middle', 'M_readout'}

    def _metadata(model):
        if 'metadata' in model:
            return dict(model['metadata'])
        raw = model.get('metadata_json', np.asarray('{}'))
        return json.loads(str(raw.item() if hasattr(raw, 'item') else raw))

    def _indices(model, metadata, supplied=None):
        aliases = {'ground': ('ground', 'ground_index', 'index_ground', 'i0'), 'sigma': ('sigma', 'sigma_index', 'index_sigma', 'i_sigma'), 'epsilon': ('epsilon', 'eps', 'epsilon_index', 'eps_index', 'index_epsilon', 'i_epsilon'), 'sigma_prime': ('sigma_prime', 'sp', 'sigma_prime_index', 'sp_index', 'index_sigma_prime', 'i_sigma_prime')}
        containers = [supplied or {}, metadata.get('indices', {}), metadata.get('state_indices', {}), metadata.get('static', {}), metadata, model]
        out = {}
        for name, names in aliases.items():
            for container in containers:
                for alias in names:
                    if alias in container and np.asarray(container[alias]).ndim == 0:
                        try:
                            out[name] = int(container[alias])
                        except (ValueError, TypeError):
                            continue
                        break
                if name in out:
                    break
        out.setdefault('ground', 0)
        missing = set(aliases) - set(out)
        if missing:
            raise ValueError(f'Missing GLOBAL eigenbasis state indices: {sorted(missing)}')
        if len(set(out.values())) != 4:
            raise ValueError('Ground, sigma, epsilon and sigma-prime must be distinct indices')
        return out

    def _complex_json(value):
        value = complex(value)
        return {'real': value.real, 'imag': value.imag}

    def target_reference_rhs(t, reference, field_a, field_b, calibration):
        """Strict target-only reference; calibration accepts no excited-state link.

    reference[0] is the first-order intermediate amplitude, reference[1] the
    second-order sigma-prime amplitude, both in the interaction picture.
    This function deliberately has no access to model matrices or direct C.
    """
        if set(calibration) != CALIBRATION_KEYS:
            raise ValueError('Reference requires exactly five vacuum-leg calibration inputs')
        ea = calibration['gap_intermediate']
        ec = calibration['gap_output']
        derivative = np.empty_like(reference)
        derivative[0] = -1j * calibration['M_first'] * field_a * np.exp(1j * ea * t)
        derivative[1] = -1j * calibration['M_middle'] * field_b * np.exp(1j * (ec - ea) * t) * reference[0]
        return derivative

    def extract_mixed_pulse(s_full, s_second, reference):
        """Data-only division; accepts no model, metadata, or excited-state link."""
        reference = np.asarray(reference, complex)
        if np.min(abs(reference)) < 1e-20:
            raise FloatingPointError('Target-only reference is too small')
        full = np.asarray(s_full, complex) / reference
        second = np.asarray(s_second, complex) / reference
        return (full, second, full - second)

    def simulate_mixed_model(model, areas=(0.005, 0.02, 0.1), *, cycles=96.0, ramp_cycles=6.0, steps_per_cycle=256, sample_stride=1, readout='sigma_prime', channel='epsilon_first', output_path=None, indices=None, calibration=None, area_ratio=1.0, progress=False, model_source=None):
        """Return complete-model and target-reference phase traces plus their ratios.

    All trace arrays have axes [area, phase, saved readout time]. Areas specify
    the nominal A-tone area; the B-tone area is area_ratio times this value.
    Full-grid trapezoidal locks are accumulated independently of sample_stride.
    The default calibration uses only vacuum legs and target gaps; an external
    calibration dict can replace those five values. No direct C is computed here; any posterior audit is the caller's responsibility.
    """
        started = time.perf_counter()
        metadata = _metadata(model)
        idx = _indices(model, metadata, indices)
        ground, sigma, epsilon, sigma_prime = (idx[k] for k in ('ground', 'sigma', 'epsilon', 'sigma_prime'))
        energy = np.asarray(model.get('energy', model.get('energies')), dtype=float)
        if energy.ndim != 1 or not np.all(np.isfinite(energy)):
            raise ValueError('Finite one-dimensional model energy array required')
        if min(idx.values()) < 0 or max(idx.values()) >= len(energy):
            raise ValueError('State index lies outside the supplied eigenbasis')
        energy = energy - energy[ground]
        if np.min(energy) < -1e-09:
            raise ValueError('Provided ground index is not a ground state')
        if channel not in ('epsilon_first', 'sigma_first'):
            raise ValueError('channel must be epsilon_first or sigma_first')
        first_key, middle_key, intermediate, middle_vacuum = ('O_epsilon', 'O_sigma', epsilon, sigma) if channel == 'epsilon_first' else ('O_sigma', 'O_epsilon', sigma, epsilon)
        a = np.asarray(model[first_key], dtype=complex)
        b = np.asarray(model[middle_key], dtype=complex)
        qkey = {'sigma_prime': 'O_sigma_prime', 'O_sigma_prime': 'O_sigma_prime', 'sigma': 'O_sigma', 'bare': 'O_sigma', 'O_sigma': 'O_sigma'}.get(readout)
        if qkey is None:
            raise ValueError('readout must be sigma_prime or sigma')
        q = np.asarray(model[qkey], dtype=complex)
        for name, operator in (('A', a), ('B', b), ('Q', q)):
            if operator.shape != (len(energy), len(energy)) or not np.all(np.isfinite(operator)):
                raise ValueError(f'Invalid {name} matrix')
            if np.max(abs(operator - operator.conj().T)) > 1e-09:
                raise ValueError(f'{name} must be Hermitian')
        if calibration is None:
            calibration = dict(gap_intermediate=float(energy[intermediate]), gap_output=float(energy[sigma_prime]), M_first=complex(a[intermediate, ground]), M_middle=complex(b[middle_vacuum, ground]), M_readout=complex(q[sigma_prime, ground]))
        else:
            calibration = dict(calibration)
        if set(calibration) != CALIBRATION_KEYS:
            raise ValueError('Supply exactly the five declared calibration entries')
        if not 0 < calibration['gap_intermediate'] < calibration['gap_output']:
            raise ValueError('Target gaps must obey 0 < intermediate gap < output gap')
        if min((abs(calibration[k]) for k in ('M_first', 'M_middle', 'M_readout'))) < 1e-14:
            raise ValueError('A required vacuum calibration leg vanishes')
        areas = np.asarray(areas, dtype=float)
        if areas.ndim != 1 or len(areas) == 0 or np.any(~np.isfinite(areas)) or np.any(areas <= 0):
            raise ValueError('areas must be finite and positive')
        if cycles <= 0 or ramp_cycles < 0 or steps_per_cycle < 32 or (sample_stride < 1) or (area_ratio <= 0):
            raise ValueError('Invalid pulse duration, resolution, sampling stride or relative tone area')
        if sample_stride != int(sample_stride):
            raise ValueError('sample_stride must be an integer')
        sample_stride = int(sample_stride)
        omega1 = float(calibration['gap_intermediate'])
        omega_lock = float(calibration['gap_output'])
        omega2 = omega_lock - omega1
        period = 2 * np.pi / omega_lock
        nr = int(round(ramp_cycles * steps_per_cycle))
        ns = int(round((ramp_cycles + cycles) * steps_per_cycle))
        if not np.isclose(nr, ramp_cycles * steps_per_cycle) or not np.isclose(ns, (ramp_cycles + cycles) * steps_per_cycle):
            raise ValueError('Cycle counts must yield integer integration steps')
        tr, tm, total = (ramp_cycles * period, cycles * period, (ramp_cycles + cycles) * period)
        times = np.linspace(0.0, total, ns + 1)
        dt = total / ns
        saved_indices = np.unique(np.r_[np.arange(nr, ns + 1, sample_stride), ns]).astype(int)
        slots = np.full(ns + 1, -1, dtype=int)
        slots[saved_indices] = np.arange(len(saved_indices))
        batch = len(areas) * 4
        dimension = len(energy)
        state = np.zeros((dimension, 3 * batch), dtype=complex)
        state[ground, :batch] = 1.0
        reference = np.zeros((2, batch), dtype=complex)
        phase1, phase2 = (np.tile(PHASE_SHIFTS[:, k], len(areas)) for k in (0, 1))
        amplitude_a = np.repeat(areas / total, 4)
        amplitude_b = amplitude_a * area_ratio
        names = ('full_traces', 'second_traces', 'reference_traces', 'dyson_02_traces', 'dyson_11_traces')
        traces = {name: np.empty((len(areas), 4, len(saved_indices))) for name in names}
        locks = {name: np.zeros((len(areas), 4), dtype=complex) for name in names}
        max_norm_error = 0.0
        max_dyson_norm2_error = 0.0

        def rhs(t, psi, ref):
            envelope = 1.0 if tr == 0 or t >= tr else np.sin(np.pi * t / (2 * tr)) ** 2
            fa = amplitude_a * envelope * np.cos(omega1 * t + phase1)
            fb = amplitude_b * envelope * np.cos(omega2 * t + phase2)
            rotate = np.exp(-1j * energy * t)
            rotated = rotate[:, None] * psi[:, :2 * batch]
            applied = a @ rotated * np.r_[fa, fa] + b @ rotated * np.r_[fb, fb]
            applied *= -1j * rotate.conj()[:, None]
            derivative = np.empty_like(psi)
            derivative[:, :batch] = applied[:, :batch]
            derivative[:, batch:2 * batch] = -1j * rotate.conj()[:, None] * (a[:, ground, None] * fa + b[:, ground, None] * fb)
            derivative[:, 2 * batch:] = applied[:, batch:]
            return (derivative, target_reference_rhs(t, ref, fa, fb, calibration))
        for step, t in enumerate(times):
            if step >= nr:
                physical = np.exp(-1j * energy * t)[:, None] * state
                full, first, second = (physical[:, j * batch:(j + 1) * batch] for j in range(3))
                full_obs = np.einsum('ij,ij->j', full.conj(), q @ full).real
                second_02 = 2 * np.real(q[ground] @ second)
                second_11 = np.einsum('ij,ij->j', first.conj(), q @ first).real
                reference_obs = 2 * np.real(np.conj(calibration['M_readout']) * np.exp(-1j * omega_lock * t) * reference[1])
                observations = (full_obs, second_02 + second_11, reference_obs, second_02, second_11)
                weight = 0.5 if step in (nr, ns) else 1.0
                multiplier = 2 * dt / tm * weight * np.exp(-1j * omega_lock * t)
                for name, values in zip(names, observations):
                    shaped = values.reshape(len(areas), 4)
                    locks[name] += multiplier * shaped
                    if slots[step] >= 0:
                        traces[name][:, :, slots[step]] = shaped
            if step == ns:
                break
            k1, r1 = rhs(t, state, reference)
            k2, r2 = rhs(t + dt / 2, state + dt * k1 / 2, reference + dt * r1 / 2)
            k3, r3 = rhs(t + dt / 2, state + dt * k2 / 2, reference + dt * r2 / 2)
            k4, r4 = rhs(t + dt, state + dt * k3, reference + dt * r3)
            state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            reference += dt * (r1 + 2 * r2 + 2 * r3 + r4) / 6
            norm = np.sum(abs(state[:, :batch]) ** 2, axis=0)
            if not np.all(np.isfinite(norm)):
                raise FloatingPointError('Nonfinite full-state norm')
            max_norm_error = max(max_norm_error, float(np.max(abs(norm - 1))))
            dyson_norm2 = 2 * state[ground, 2 * batch:].real + np.sum(abs(state[:, batch:2 * batch]) ** 2, axis=0)
            max_dyson_norm2_error = max(max_dyson_norm2_error, float(np.max(abs(dyson_norm2))))
            if progress and (step + 1) % max(1, ns // 8) == 0:
                print(f'mixed {step + 1}/{ns} D={dimension} elapsed={time.perf_counter() - started:.2f}s', flush=True)
        signals = {name: values @ PHASE_SIGNS for name, values in locks.items()}
        k = signals['reference_traces']
        if np.min(abs(k)) < 1e-20:
            raise FloatingPointError('Target-only reference is too small for a stable ratio')
        cfull, csecond, higher = extract_mixed_pulse(signals['full_traces'], signals['second_traces'], k)
        report = dict(schema_version='1.0', source=model_source, source_metadata=metadata, indices=idx, readout=qkey, channel=channel, dimension=dimension, cycles=float(cycles), ramp_cycles=float(ramp_cycles), steps_per_cycle=int(steps_per_cycle), sample_stride=sample_stride, area_ratio=float(area_ratio), dt=dt, T_ramp=tr, T_measure=tm, T_total=total, omega1=omega1, omega2=omega2, omega_lock=omega_lock, calibration={key: _complex_json(value) if key.startswith('M_') else float(value) for key, value in calibration.items()}, reference_path=f'ONLY 0 --{first_key}--> {channel.removesuffix('_first')} --unit-link {middle_key}--> sigma_prime', reference_readout='ONLY 0 <-> sigma_prime, with vacuum M_readout', reverse_order='Present in full and complete Dyson second order, absent from target reference', signal_convention='s=S4/4; four drive signs=(+,-,-,+)/4', max_full_norm_error=max_norm_error, max_Dyson_order2_norm_identity_error=max_dyson_norm2_error, maximum_energy_phase_step=float(np.ptp(energy) * dt), samples_per_fastest_retained_period=float(2 * np.pi / (np.ptp(energy) * dt)) if np.ptp(energy) > 0 else None, elapsed_seconds=time.perf_counter() - started, norm_policy='Full state is not renormalized; norm conservation is an independent diagnostic', audit_direct_use='Not read by this integrator, reference or extractor; caller may audit after return')
        result = dict(areas=areas, times=times[saved_indices], saved_step_indices=saved_indices, phase_shifts=PHASE_SHIFTS, phase_signs=PHASE_SIGNS, s_full=signals['full_traces'], s_second=signals['second_traces'], K=k, C_full=cfull, C_second=csecond, higher=higher, higher_real=higher.real, higher_imag=higher.imag, s_second_02=signals['dyson_02_traces'], s_second_11=signals['dyson_11_traces'], full_locks=locks['full_traces'], second_locks=locks['second_traces'], reference_locks=locks['reference_traces'], metadata_json=np.asarray(json.dumps(report, ensure_ascii=False)), **traces)
        return result

    def _inputs(E, A, B, C, eta):
        E = np.asarray(E, dtype=float)
        if E.ndim != 1 or len(E) < 2 or (not np.all(np.isfinite(E))):
            raise ValueError('E must be a finite 1D energy array with vacuum at index zero')
        E = E - E[0]
        if np.min(E) < -1e-10:
            raise ValueError('Index zero must be a ground state')
        operators = [np.asarray(operator, dtype=complex) for operator in (A, B, C)]
        if any((operator.shape != (len(E), len(E)) or not np.all(np.isfinite(operator)) for operator in operators)):
            raise ValueError('Every operator must be a finite square matrix matching E')
        if not np.isfinite(eta) or eta <= 0:
            raise ValueError('eta must be positive and finite')
        return (E, *operators)

    def _numerators(A, B, C):
        return (C[0, :, None] * B * A[None, :, 0], -B[0, :, None] * C * A[None, :, 0], -A[0, :, None] * C * B[None, :, 0], A[0, :, None] * B * C[None, :, 0])

    def ordered_response(E, A, B, C, Omega, w, eta):
        """All four Lehmann terms of chi_{C;BA}(Omega,w), scalar or broadcast grid.

    The terms are CBA - BCA - ACB + ABC, with their distinct denominators.
    This function never identifies or retains only a target matrix element.
    """
        E, A, B, C = _inputs(E, A, B, C, eta)
        omegas, ws = np.broadcast_arrays(np.asarray(Omega, dtype=float), np.asarray(w, dtype=float))
        numerators = _numerators(A, B, C)
        em, en = (E[:, None], E[None, :])
        result = np.empty(omegas.size, dtype=complex)
        for index, (output, first) in enumerate(zip(omegas.flat, ws.flat)):
            transition = output + em - en + 1j * eta
            result[index] = np.sum(numerators[0] / ((output - em + 1j * eta) * (first - en + 1j * eta))) + np.sum(numerators[1] / (transition * (first - en + 1j * eta))) + np.sum(numerators[2] / (transition * (first + em + 1j * eta))) + np.sum(numerators[3] / ((output + en + 1j * eta) * (first + em + 1j * eta)))
        result = result.reshape(omegas.shape)
        return complex(result) if result.ndim == 0 else result

    def full_response(E, A, B, C, Omega, w, eta):
        """Both tone orders for A at w and B at Omega-w, including four paths each."""
        return ordered_response(E, A, B, C, Omega, w, eta) + ordered_response(E, B, A, C, Omega, np.asarray(Omega) - np.asarray(w), eta)

    def response_grid(E, A, B, C, gap_first, gap_output, eta, *, halfwidth=None, points=9):
        """Construct a full response grid. Full matrices are confined to this stage."""
        if halfwidth is None:
            halfwidth = 4 * eta
        if halfwidth <= 0 or points < 3 or int(points) != points:
            raise ValueError('Use positive halfwidth and at least three points per axis')
        offsets = np.linspace(-halfwidth, halfwidth, int(points))
        d1, ds = np.meshgrid(offsets, offsets, indexing='ij')
        w = gap_first + d1
        output = gap_output + ds
        values = full_response(E, A, B, C, output, w, eta)
        return {'delta_first': d1, 'delta_output': ds, 'omega_first': w, 'omega_output': output, 'response': values, 'eta': float(eta), 'gap_first': float(gap_first), 'gap_output': float(gap_output), 'halfwidth': float(halfwidth), 'points': int(points)}

    def canonical_laurent_design(delta_first, delta_output, eta, degree=4):
        """Canonical nonredundant two-variable Laurent basis, with physical units."""
        if degree < 0 or int(degree) != degree or eta <= 0:
            raise ValueError('degree must be nonnegative integer and eta positive')
        d1, ds = np.broadcast_arrays(np.asarray(delta_first, float), np.asarray(delta_output, float))
        d1, ds = (d1.ravel(), ds.ravel())
        D1, Ds = (d1 + 1j * eta, ds + 1j * eta)
        columns, labels = ([1 / (D1 * Ds)], ['double_pole_residue'])
        for q in range(degree + 1):
            columns.append(ds ** q / D1)
            labels.append(f'output_offset^{q}/D_first')
        for p in range(degree + 1):
            columns.append(d1 ** p / Ds)
            labels.append(f'first_offset^{p}/D_output')
        for total in range(degree + 1):
            for p in range(total + 1):
                columns.append(d1 ** p * ds ** (total - p))
                labels.append(f'first_offset^{p}*output_offset^{total - p}')
        return (np.column_stack(columns), labels)

    def canonical_laurent_fit(delta_first, delta_output, response, eta, *, degree=4, ground_normalization=1.0):
        """Data-only extraction: response samples, frequency offsets and ground inputs.

    This interface accepts neither Hamiltonian matrices nor a target/direct OPE
    value. ground_normalization = M_readout * M_probe * M_first, all measured
    from vacuum-to-target transitions. It is not fitted to the nonlinear data.
    """
        normalization = float(ground_normalization)
        if not np.isfinite(normalization) or normalization == 0:
            raise ValueError('ground_normalization must be finite and nonzero; its measured sign is retained')
        design, labels = canonical_laurent_design(delta_first, delta_output, eta, degree)
        values = np.asarray(response, complex).ravel()
        if len(values) != len(design) or not np.all(np.isfinite(values)):
            raise ValueError('response must contain one finite value per grid point')
        if len(values) < design.shape[1]:
            raise ValueError('Insufficient samples for the requested canonical degree')
        norms = np.linalg.norm(design, axis=0)
        scaled = design / norms
        scaled_coefficients, _, rank, singular_values = np.linalg.lstsq(scaled, values, rcond=None)
        coefficients = scaled_coefficients / norms
        predicted = design @ coefficients
        residual = values - predicted
        residue = complex(coefficients[0])
        residue_weights = np.linalg.pinv(scaled)[0] / norms[0]
        response_norm = np.linalg.norm(values)
        return {'residue': residue, 'C_extracted': residue / normalization, 'degree': int(degree), 'samples': int(len(values)), 'columns': int(design.shape[1]), 'rank': int(rank), 'full_rank': bool(rank == design.shape[1]), 'condition_number_scaled': float(singular_values[0] / singular_values[-1]), 'smallest_singular_value_scaled': float(singular_values[-1]), 'absolute_rms_residual': float(np.sqrt(np.mean(abs(residual) ** 2))), 'relative_rms_residual': float(np.linalg.norm(residual) / response_norm) if response_norm else 0.0, 'residue_noise_variance_factor': float(np.sum(abs(residue_weights) ** 2)), 'ground_normalization': normalization, 'coefficients': coefficients, 'coefficient_labels': labels, 'fitted_response': predicted.reshape(np.shape(response)), 'residual': residual.reshape(np.shape(response)), 'residue_weights': residue_weights}

    def build_mixed_model(length, g=0.856, states=96):
        """Build projected matrices and vacuum-calibrated Qprime; no target C input."""
        build_model = _unit_tci_model_calc.build_model
        energy, z, q, static, bridge = build_model(length, g=g, states=states, auxiliary='XZ')
        ne = static['retained_even']
        no = static['retained_odd']
        aux = np.zeros_like(z)
        aux[:ne, ne:] = bridge
        aux[ne:, :ne] = bridge.conj().T
        sigma = ne + int(static['sigma_index_odd'])
        epsilon = int(static['epsilon_index_even'])
        prime = ne + 1
        beta = float(np.real(aux[sigma, 0] / z[sigma, 0]))
        qp = beta * z - aux
        phases = np.ones(len(energy))
        for i, link in [(sigma, z[sigma, 0]), (epsilon, q[epsilon, 0]), (prime, qp[prime, 0])]:
            if abs(link.imag) > 1e-09 or abs(link.real) < 1e-12:
                raise ValueError('Non-real or zero calibration leg')
            phases[i] = np.sign(link.real)
        for op in [z, q, qp, aux]:
            op *= phases[:, None] * phases[None, :]
        meta = dict(L=length, g=g, retained_even=ne, retained_odd=no, indices=dict(ground=0, sigma=sigma, epsilon=epsilon, sigma_prime=prime), beta=beta)
        return dict(energy=energy, O_sigma=z, O_epsilon=q, O_sigma_prime=qp, O_aux=aux, metadata=meta)

    def mixed_frequency_from_model(model, calibration, channel, eta, points=9, degree=4):
        """Generate complete response, then pass only its samples and linear inputs to fit."""
        a, b = ('O_epsilon', 'O_sigma') if channel == 'epsilon_first' else ('O_sigma', 'O_epsilon')
        grid = response_grid(model['energy'], model[a], model[b], model['O_sigma_prime'], calibration['gap_intermediate'], calibration['gap_output'], eta, points=points)
        normalization = float(np.real(np.conj(calibration['M_readout']) * calibration['M_middle'] * calibration['M_first']))
        fit = canonical_laurent_fit(grid['delta_first'], grid['delta_output'], grid['response'], eta, degree=degree, ground_normalization=normalization)
        return (grid, fit)
    return _Namespace(**locals())
_unit_mixed_model_calc = _define_mixed_model_calc()

# Original implementation: st_53_calc.py
def _define_st_53_calc():
    import sys
    sys.dont_write_bytecode = True
    from pathlib import Path
    import json
    import numpy as np
    import pandas as pd
    mixed = _unit_mixed_model_calc
    linear = _unit_linear_calibration_calc
    LENGTHS = range(10, 29, 2)
    GAP_LENGTHS = range(6, 29, 2)
    G_NODES = np.array([0.85587, 0.856, 0.85608])
    G0 = 0.856
    H = 0.001
    STATES = 96
    CHANNELS = ('epsilon_first', 'sigma_first')
    FAMILIES = {'allowed_two': (1.2, 2.0), 'allowed_three_24': (1.2, 2.0, 2.4), 'phenomenological_three_3': (1.2, 2.0, 3.0), 'stress_only': (2.0,), 'empirical_1': (1.0, 2.0), 'empirical_08': (0.8, 2.0)}
    GAP_FAMILIES = ((1.2, 2.0), (1.2, 2.0, 2.4), (1.2, 2.0, 3.0))
    MINIMA = (10, 12, 14, 16)
    MAX_LENGTHS = (26, 28)
    PRIMARY_FAMILIES = ('allowed_two', 'allowed_three_24')
    OUTPUT = Path(__file__).with_name('st_53.csv')

    def least_squares(X, y):
        scales = np.linalg.norm(X, axis=0)
        beta, _, rank, singular = np.linalg.lstsq(X / scales, y, rcond=None)
        beta /= scales
        weights = np.linalg.pinv(X / scales)[0] / scales[0]
        error = X @ beta - y
        return (beta, dict(rank=int(rank), columns=X.shape[1], residual_dof=len(y) - X.shape[1], rms=float(np.sqrt(np.mean(error ** 2))), max_residual=float(max(abs(error))), scaled_condition=float(singular[0] / singular[-1]), intercept_weights_json=json.dumps(weights.tolist()), intercept_noise_amplification_l1=float(sum(abs(weights)))))

    def matrix(L, powers):
        L = np.asarray(L, float)
        return np.column_stack([np.ones_like(L)] + [L ** (-p) for p in powers])

    def interpolate(group, g):
        values = np.array([group.loc[np.isclose(group.g, node, rtol=0, atol=1e-10), 'C_real'].item() for node in G_NODES])
        x = (G_NODES - 0.856) / 0.0001
        coefficients = np.linalg.solve(np.vander(x, 3, increasing=True), values)
        target = (g - 0.856) / 0.0001
        quadratic = float(np.dot([1.0, target, target ** 2], coefficients))
        linear = float(np.interp(g, G_NODES[[0, -1]], values[[0, -1]]))
        return (quadratic, linear, coefficients)

    def condition_data(frame, candidates, maxL):
        rows = []
        slopes = []
        for length in range(10, maxL + 1, 2):
            for channel in CHANNELS:
                group = frame[(frame.L == length) & (frame.channel == channel)]
                for g in G_NODES:
                    if np.count_nonzero(np.isclose(group.g, g, rtol=0, atol=1e-10)) != 1:
                        raise ValueError(f'Need exactly one response for L={length}, channel={channel}, g={g}')
                central, _, coef = interpolate(group, 0.856)
                slopes.append(dict(L=length, channel=channel, dC_dg=coef[1] / 0.0001, d2C_dg2=2 * coef[2] / 0.0001 ** 2, scaled_derivative=coef[1] / 0.0001 / length ** 0.8))
                for candidate in candidates.itertuples():
                    value, linear, _ = interpolate(group, candidate.g_c)
                    rows.append(dict(candidate_id=candidate.candidate_id, g_c=candidate.g_c, L=length, channel=channel, C_real=value, C_center=central, shift_from_center=value - central, linear_C_real=linear, quadratic_minus_linear=value - linear))
        return (pd.DataFrame(rows), pd.DataFrame(slopes))

    def independent_fits(data, maxL):
        fits = []
        holdouts = []
        for (candidate, channel), group in data.groupby(['candidate_id', 'channel']):
            for family, powers in FAMILIES.items():
                for low in MINIMA:
                    train = group[group.L >= low].sort_values('L')
                    if len(train) < len(powers) + 3:
                        continue
                    beta, diag = least_squares(matrix(train.L, powers), train.C_real.to_numpy())
                    beta_linear, _ = least_squares(matrix(train.L, powers), train.linear_C_real.to_numpy())
                    fits.append(dict(candidate_id=candidate, g_c=group.g_c.iloc[0], channel=channel, family=family, primary_family=family in PRIMARY_FAMILIES, L_min=low, L_max=maxL, C_infinite=beta[0], C_infinite_linear_interpolation=beta_linear[0], interpolation_intercept_shift=beta[0] - beta_linear[0], coefficients=json.dumps(beta.tolist()), **diag))
                    for upper in (20, 22, 24, 26):
                        subset = train[train.L <= upper]
                        test = train[train.L > upper]
                        if len(subset) < len(powers) + 3 or test.empty:
                            continue
                        b, d = least_squares(matrix(subset.L, powers), subset.C_real.to_numpy())
                        predictions = matrix(test.L, powers) @ b
                        for row, prediction in zip(test.itertuples(), predictions):
                            holdouts.append(dict(candidate_id=candidate, g_c=row.g_c, channel=channel, family=family, L_min=low, L_train_max=upper, L_test=row.L, prediction=prediction, observed=row.C_real, error=prediction - row.C_real, scope='OPE held out; g candidate calibrated independently from gaps', **d))
        return (pd.DataFrame(fits), pd.DataFrame(holdouts))

    def joint_fits(data, maxL, independent):
        rows = []
        for candidate, group in data.groupby('candidate_id'):
            for family, powers in FAMILIES.items():
                for low in MINIMA:
                    table = group[group.L >= low].sort_values(['channel', 'L'])
                    if table.L.nunique() < len(powers) + 3:
                        continue
                    L = table.L.to_numpy(float)
                    X = np.column_stack([np.ones(len(table))] + [(table.channel.to_numpy() == channel) * L ** (-p) for channel in CHANNELS for p in powers])
                    beta, diag = least_squares(X, table.C_real.to_numpy())
                    beta_linear, _ = least_squares(X, table.linear_C_real.to_numpy())
                    singles = independent[(independent.candidate_id == candidate) & (independent.family == family) & (independent.L_min == low)]
                    separate_rss = sum((row.rms ** 2 * (row.residual_dof + row.columns) for row in singles.itertuples()))
                    joint_rss = diag['rms'] ** 2 * len(table)
                    rows.append(dict(candidate_id=candidate, g_c=group.g_c.iloc[0], family=family, primary_family=family in PRIMARY_FAMILIES, L_min=low, L_max=maxL, C_infinite=beta[0], independent_intercept_spread=float(np.ptp(singles.C_infinite)), C_infinite_linear_interpolation=beta_linear[0], interpolation_intercept_shift=beta[0] - beta_linear[0], joint_to_independent_rss=joint_rss / separate_rss if separate_rss else None, coefficients=json.dumps(beta.tolist()), **diag))
        return pd.DataFrame(rows)

    def joint_holdouts(data):
        rows = []
        for candidate, group in data.groupby('candidate_id'):
            for family, powers in FAMILIES.items():
                for low in MINIMA:
                    for upper in (20, 22, 24, 26):
                        train = group[(group.L >= low) & (group.L <= upper)].sort_values(['channel', 'L'])
                        test = group[group.L > upper]
                        if train.L.nunique() < len(powers) + 3 or test.empty:
                            continue

                        def design(table):
                            L = table.L.to_numpy(float)
                            return np.column_stack([np.ones(len(table))] + [(table.channel.to_numpy() == channel) * L ** (-p) for channel in CHANNELS for p in powers])
                        beta, diag = least_squares(design(train), train.C_real.to_numpy())
                        for row, prediction in zip(test.itertuples(), design(test) @ beta):
                            rows.append(dict(candidate_id=candidate, family=family, L_min=low, L_train_max=upper, L_test=row.L, channel=row.channel, prediction=prediction, observed=row.C_real, error=prediction - row.C_real, scope='Retrospective OPE-only holdout; independent gap candidate uses full size range', **diag))
        return pd.DataFrame(rows)

    def envelope(frame, keys):
        rows = []
        for name, group in frame.groupby(keys):
            name = (name,) if not isinstance(name, tuple) else name
            rows.append(dict(zip(keys, name), count=len(group), minimum=float(group.C_infinite.min()), maximum=float(group.C_infinite.max()), median=float(group.C_infinite.median())))
        return rows

    def gap_arrays(points):
        ls = np.array(sorted(points.L.unique()), float)
        rr = np.empty((2, 3, len(ls)))
        for j, L in enumerate(ls):
            d = points[points.L == L].sort_values('g')
            if not np.allclose(d.g, [G0 - H, G0, G0 + H], atol=1e-13, rtol=0):
                raise ValueError('Unexpected g grid')
            rr[:, :, j] = d[['r_eps_sigma', 'r_prime_eps']].to_numpy().T
        return (ls, rr)

    def gap_scaled_fit(design, y):
        scale = np.linalg.norm(design, axis=0)
        coef, _, rank, s = np.linalg.lstsq(design / scale, y, rcond=None)
        if rank != design.shape[1]:
            raise ValueError('Rank deficient')
        return (coef / scale, float(s[0] / s[-1]))

    def gap_calibrate(ls, rr, powers, low, high, quadratic=False):
        keep = (ls >= low) & (ls <= high)
        L = ls[keep]
        r = rr[:, :, keep]
        n = len(L)
        p = len(powers)
        if n - p - 1 < 2:
            return None
        slope = (r[:, 2] - r[:, 0]) / (2 * H)
        curvature = (r[:, 2] + r[:, 0] - 2 * r[:, 1]) / (2 * H * H)
        y = (r[:, 1] - 1).ravel()
        D = np.zeros((2 * n, 2 * p))
        for c in range(2):
            D[c * n:(c + 1) * n, c * p:(c + 1) * p] = np.column_stack([L ** (-x) for x in powers])
        if quadratic:
            residuals = []
            for vec in (y, slope.ravel() * H, curvature.ravel() * H * H):
                a, _ = gap_scaled_fit(D, vec)
                residuals.append(vec - D @ a)
            cost = np.zeros(5)
            for i in range(3):
                for j in range(3):
                    cost[i + j] += np.dot(residuals[i], residuals[j])
            roots = np.polynomial.polynomial.polyroots(np.arange(1, 5) * cost[1:])
            candidates = [-1.0, 1.0] + [float(z.real) for z in roots if abs(z.imag) < 1e-08 and -1 <= z.real <= 1]
            u = min(candidates, key=lambda x: np.polynomial.polynomial.polyval(x, cost))
            delta = u * H
            corrected = y + slope.ravel() * delta + curvature.ravel() * delta * delta
            a, _ = gap_scaled_fit(D, corrected)
            _, condition = gap_scaled_fit(np.column_stack([D, (slope.ravel() + 2 * curvature.ravel() * delta) * H]), corrected)
            residual = D @ a - corrected
        else:
            b, condition = gap_scaled_fit(np.column_stack([D, slope.ravel()]), y)
            a = b[:-1]
            delta = -b[-1]
            residual = D @ a - (y + slope.ravel() * delta)
        row = dict(powers='+'.join(map(str, powers)), L_min=low, L_max=high, n_sizes=n, model='quadratic_g_interpolation' if quadratic else 'linear_g_interpolation', g_c=G0 + delta, delta_g=delta, inside_original_bracket=abs(delta) <= H, max_normalized_gap_residual=float(np.max(abs(residual))), rms_normalized_gap_residual=float(np.sqrt(np.mean(residual ** 2))), scaled_condition=condition, coefficients_json=json.dumps(a.tolist()), max_retuning_curvature=float(np.max(abs(curvature * delta * delta))))
        return (row, (L, r, a, slope, curvature, delta))

    def gap_heldout(ls, rr, powers, low, high, quadratic):
        ans = gap_calibrate(ls, rr, powers, low, high, quadratic)
        if ans is None:
            return []
        fit, (L, r, a, slope, curvature, delta) = ans
        p = len(powers)
        test = ls > high
        if not np.any(test):
            return []
        x = np.column_stack([np.ones(len(L)), *[L ** (-ex) for ex in powers]])
        lt = ls[test]
        xt = np.column_stack([np.ones(len(lt)), *[lt ** (-ex) for ex in powers]])
        rows = []
        for c, name in enumerate(('epsilon_over_sigma', 'sigma_prime_over_epsilon')):
            sb, sc = gap_scaled_fit(x, slope[c] / L ** 0.8)
            qb, qc = gap_scaled_fit(x, curvature[c] / L ** 1.6)
            st = xt @ sb * lt ** 0.8
            qt = xt @ qb * lt ** 1.6
            decay = np.column_stack([lt ** (-ex) for ex in powers]) @ a[c * p:(c + 1) * p]
            for gi, dg in enumerate((-H, 0.0, H)):
                pred = 1 + decay + st * (dg - delta)
                if quadratic:
                    pred += qt * (dg * dg - delta * delta)
                for j, length in enumerate(lt):
                    rows.append(dict(**{k: fit[k] for k in ('powers', 'L_min', 'L_max', 'model', 'g_c')}, channel=name, heldout_L=int(length), g=G0 + dg, predicted=float(pred[j]), observed=float(rr[c, gi, test][j]), error=float(pred[j] - rr[c, gi, test][j]), slope_condition=sc, curvature_condition=qc, use='retrospective holdout; slopes and curvature also predicted from training sizes'))
        return rows

    def calculate():
        responses = []
        gaps = []
        for L in LENGTHS:
            for coupling in G_NODES:
                states = (16 if coupling == G0 else 8) if L == 28 else (10000 if L <= 12 else STATES) if coupling == G0 else STATES if L in (14, 18) else 32
                model = mixed.build_mixed_model(L, g=float(coupling), states=states)
                calibration = linear.calibrate_mixed_model(model)
                model['O_sigma_prime'] = calibration['beta'] * model['O_sigma'] - model['O_aux']
                eta = 0.01 * calibration['epsilon_first']['gap_intermediate']
                for channel in CHANNELS:
                    grid, fit = mixed.mixed_frequency_from_model(model, calibration[channel], channel, eta)
                    value = fit['C_extracted']
                    responses.append(dict(L=L, g=float(coupling), channel=channel, C_real=value.real, C_imag=value.imag))
        for L in GAP_LENGTHS:
            for coupling in [G0 - H, G0, G0 + H]:
                model = mixed.build_mixed_model(L, g=coupling, states=8)
                indices = model['metadata']['indices']
                E = model['energy']
                ds = E[indices['sigma']]
                de = E[indices['epsilon']]
                dp = E[indices['sigma_prime']]
                gaps.append(dict(L=L, g=coupling, gap_sigma=ds, gap_epsilon=de, gap_sigma_prime=dp, r_eps_sigma=de / ds / (8 / 3), r_prime_eps=dp / de / (35 / 8)))
        response = pd.DataFrame(responses)
        points = pd.DataFrame(gaps)
        ls, rr = gap_arrays(points)
        candidates = []
        for powers in GAP_FAMILIES:
            for low in MINIMA:
                for quadratic in [False, True]:
                    result = gap_calibrate(ls, rr, powers, low, max(GAP_LENGTHS), quadratic)
                    if result is None:
                        continue
                    row = result[0]
                    row['candidate_id'] = ('quad_' if quadratic else 'gap_') + '_'.join((str(p).replace('.', 'p') for p in powers)) + '_Lmin' + str(low)
                    candidates.append(row)
        candidates = pd.concat([pd.DataFrame(candidates), pd.DataFrame([dict(candidate_id='working_g', g_c=G0, model='working')])], ignore_index=True)
        if np.any((candidates.g_c < G_NODES.min()) | (candidates.g_c > G_NODES.max())):
            raise ValueError('Gap-calibrated coupling lies outside response grid; expand G_NODES')
        outputs = []
        diagnostics = {name: [] for name in ('conditioned', 'sensitivity', 'holdouts', 'joint_holdouts')}
        for maxL in MAX_LENGTHS:
            data, derivatives = condition_data(response, candidates, maxL)
            independent, holdouts = independent_fits(data, maxL)
            joint = joint_fits(data, maxL, independent)
            shared_holdouts = joint_holdouts(data)
            for name, table in [('conditioned', data), ('sensitivity', derivatives), ('holdouts', holdouts), ('joint_holdouts', shared_holdouts)]:
                diagnostics[name].append(table.assign(L_max=maxL))
            independent['fit_kind'] = 'independent'
            joint['fit_kind'] = 'shared_intercept'
            joint['channel'] = 'shared'
            outputs.extend((independent, joint))
        for name, tables in diagnostics.items():
            pass
        return pd.concat(outputs, ignore_index=True)
    return _Namespace(**locals())
_unit_st_53_calc = _define_st_53_calc()

def calculate():
    fits=_unit_st_53_calc.calculate()
    fits.insert(0,'record_type','fit')
    rows=[]
    for upper in _unit_st_53_calc.MAX_LENGTHS:
        selected=fits[(fits.L_max==upper)&fits.family.isin(_unit_st_53_calc.PRIMARY_FAMILIES)
                      &fits.candidate_id.str.startswith('gap_')]
        row=dict(record_type='table',L_max=upper,
                 coupling_candidates=selected.candidate_id.nunique(),
                 lower_size_cutoffs=selected.L_min.nunique(),
                 correction_families=selected.family.nunique())
        for channel in ('epsilon_first','sigma_first','shared'):
            group=selected[selected.channel==channel]
            if group.empty:raise ValueError(f'Missing free-intercept envelope: {upper}/{channel}')
            row[channel+'_minimum']=float(group.C_infinite.min())
            row[channel+'_maximum']=float(group.C_infinite.max())
        rows.append(row)
    return pd.concat([pd.DataFrame(rows),fits],ignore_index=True)

OUTPUT=Path(__file__).with_name('st_20.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
