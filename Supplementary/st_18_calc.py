"""Table S18: complete independent-calibration error maxima for seven series.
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

# Original implementation: tci_validation_calc.py
def _define_tci_validation_calc():
    import sys
    sys.dont_write_bytecode = True
    import json
    import time
    import numpy as np
    import pandas as pd
    from scipy.signal import find_peaks
    from scipy.optimize import least_squares
    build_mixed_model = _unit_mixed_model_calc.build_mixed_model
    simulate_mixed_model = _unit_mixed_model_calc.simulate_mixed_model
    response_grid = _unit_mixed_model_calc.response_grid
    canonical_laurent_fit = _unit_mixed_model_calc.canonical_laurent_fit
    calibrate_mixed_model = _unit_linear_calibration_calc.calibrate_mixed_model
    GAMMA = 0.0001
    SIGNS = np.array([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]])
    WEIGHTS = np.array([1.0, -1.0, -1.0, 1.0]) / 4

    def absorption(energy, operator, frequency, gamma=GAMMA):
        energy = np.asarray(energy, float) - energy[0]
        w = abs(np.asarray(operator)[1:, 0]) ** 2
        result = np.zeros(len(frequency))
        for start in range(0, len(frequency), 4096):
            sl = slice(start, start + 4096)
            result[sl] = np.sum(w[None, :] * gamma / ((frequency[sl, None] - energy[None, 1:]) ** 2 + gamma ** 2), axis=1)
        return result

    def discover_peaks(frequency, spectrum, n):
        indices, _ = find_peaks(spectrum, prominence=max(spectrum) * 1e-05, distance=8)
        if len(indices) < n:
            raise ValueError(f'Only {len(indices)} resolvable linear peaks; need {n}')
        return frequency[np.sort(indices)[:n]]

    def fit_peak(frequency, spectrum, coarse_center, gamma=GAMMA, degree=4, fixed_center=None):
        frequency = np.asarray(frequency)
        y = np.asarray(spectrum)
        x = (frequency - coarse_center) / gamma
        scale = float(max(abs(y)))
        y = y / scale
        background = np.column_stack([(x / max(abs(x))) ** k for k in range(degree + 1)])

        def linear(shift):
            design = np.column_stack((1 / (1 + (x - shift) ** 2), background))
            coeff = np.linalg.lstsq(design, y, rcond=None)[0]
            return (coeff, design @ coeff - y)
        if fixed_center is None:
            result = least_squares(lambda z: linear(z[0])[1], [0.0], bounds=(-3.0, 3.0), jac='3-point', xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=100)
            shift = float(result.x[0])
            success = bool(result.success)
        else:
            shift = (fixed_center - coarse_center) / gamma
            success = True
        coeff, res = linear(shift)
        weight = float(coeff[0] * scale * gamma)
        return {'gap': float(coarse_center + shift * gamma), 'weight': weight, 'amplitude': float(np.sqrt(max(0.0, weight))), 'relative_rms': float(np.sqrt(np.mean(res ** 2))), 'success': success, 'gamma': gamma, 'background_degree': degree}

    def sampled_peak(energy, operator, center, gamma=GAMMA):
        w = np.linspace(center - 12 * gamma, center + 12 * gamma, 481)
        return (w, absorption(energy, operator, w, gamma))

    def calibrated_probe(model, centers, alpha, gamma=GAMMA):
        p = model['O_sigma'] + alpha * model['O_aux']
        e = model['energy']
        fits = {}
        raw = {}
        for key, operator, center in [('sigma', p, centers['sigma']), ('epsilon', model['O_epsilon'], centers['epsilon'])]:
            w, y = sampled_peak(e, operator, center, gamma)
            fits[key] = fit_peak(w, y, center, gamma)
            raw[key] = (w, y)
        return ({'gap_sigma': fits['sigma']['gap'], 'gap_epsilon': fits['epsilon']['gap'], 'M_sigma': fits['sigma']['amplitude'], 'M_epsilon': fits['epsilon']['amplitude'], 'fits': fits, 'alpha': float(alpha)}, raw)

    def propagate(energy, spin, readout, calibration, *, cycles=384, ramp_cycles=6, area=0.0025, steps=256, progress=False, sample_stride=16):
        keys = {'gap_sigma', 'gap_epsilon', 'M_sigma', 'M_epsilon'}
        if set(calibration) != keys:
            raise ValueError('Reference receives exactly four linear-spectrum values')
        e = np.asarray(energy, float)
        s = np.asarray(spin, complex)
        q = np.asarray(readout, complex)
        a, b, ms, me = [calibration[k] for k in ('gap_sigma', 'gap_epsilon', 'M_sigma', 'M_epsilon')]
        period = 2 * np.pi / b
        dt = period / steps
        ramp = ramp_cycles * period
        measurement = cycles * period
        total = ramp + measurement
        amplitude = area / total
        nsteps = (ramp_cycles + cycles) * steps
        first = ramp_cycles * steps
        state = np.zeros((3, len(e), 4), complex)
        state[0, 0] = 1
        reference = np.zeros((2, 4), complex)
        locks = np.zeros((4, 4), complex)
        norm_error = 0.0
        second_norm = 0.0
        start = time.time()
        traces = []

        def rhs(t, state, reference):
            phase = np.exp(-1j * e * t)
            envelope = np.sin(np.pi * t / (2 * ramp)) ** 2 if t < ramp and ramp else 1.0
            field = amplitude * envelope * (np.cos(a * t) * SIGNS[0] + np.cos((b - a) * t) * SIGNS[1])
            multiplier = -1j * phase.conj()[:, None] * field
            result = np.empty_like(state)
            batched = s @ (phase[:, None] * np.concatenate((state[0], state[1]), axis=1))
            result[0] = multiplier * batched[:, :4]
            result[1] = multiplier * s[:, 0, None]
            result[2] = multiplier * batched[:, 4:]
            ref = np.empty_like(reference)
            ref[0] = -1j * ms * field * np.exp(1j * a * t)
            ref[1] = -1j * ms * field * np.exp(1j * (b - a) * t) * reference[0]
            return (result, ref)
        for i in range(nsteps + 1):
            t = i * dt
            if i >= first:
                phase = np.exp(-1j * e * t)
                full, one, two = phase[:, None] * state
                lock = np.exp(-1j * b * t)
                full_q = np.sum(full.conj() * (q @ full), axis=0).real
                cross = 2 * (q[0] @ two).real
                firstq = np.sum(one.conj() * (q @ one), axis=0).real
                refq = 2 * me * (reference[1] * lock).real
                values = np.stack((full_q, cross, firstq, refq))
                weight = 0.5 if i in (first, nsteps) else 1.0
                locks += weight * lock * values
                if (i - first) % sample_stride == 0 or i == nsteps:
                    traces.append(np.r_[t, values @ WEIGHTS])
            if i == nsteps:
                break
            k1, r1 = rhs(t, state, reference)
            k2, r2 = rhs(t + dt / 2, state + dt * k1 / 2, reference + dt * r1 / 2)
            k3, r3 = rhs(t + dt / 2, state + dt * k2 / 2, reference + dt * r2 / 2)
            k4, r4 = rhs(t + dt, state + dt * k3, reference + dt * r3)
            state += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            reference += dt * (r1 + 2 * r2 + 2 * r3 + r4) / 6
            norm_error = max(norm_error, float(max(abs(np.sum(abs(state[0]) ** 2, axis=0) - 1))))
            second_norm = max(second_norm, float(max(abs(2 * state[2, 0].real + np.sum(abs(state[1]) ** 2, axis=0)))))
            if progress and (i + 1) % (steps * 32) == 0:
                print('PULSE', i + 1, '/', nsteps, 'seconds', round(time.time() - start, 1), flush=True)
        if norm_error > 1e-07 or second_norm > 1e-09:
            raise ValueError(f'Pulse norm failure {norm_error} {second_norm}')
        signals = 2 * dt / measurement * (locks @ WEIGHTS)
        return (signals, dict(dt=dt, T_ramp=ramp, T_measure=measurement, T_total=total, lambda_value=amplitude, actual_envelope_area=amplitude * (measurement + ramp / 2), max_norm_error=norm_error, max_second_order_norm_error=second_norm, seconds=time.time() - start, renormalized=False), np.array(traces))

    def metadata(model):
        return model['metadata'] if 'metadata' in model else json.loads(model['metadata_json'].item())

    def subset(model, n):
        meta = json.loads(json.dumps(metadata(model)))
        ne = meta['retained_even']
        no = meta['retained_odd']
        if n > min(ne, no):
            raise ValueError('Requested cutoff exceeds available states')
        keep = np.r_[np.arange(n), ne + np.arange(n)]
        out = {'energy': model['energy'][keep]}
        for key in ('O_sigma', 'O_epsilon', 'O_sigma_prime', 'O_aux'):
            out[key] = model[key][np.ix_(keep, keep)]
        meta['indices'] = {k: v - ne + n if v >= ne else v for k, v in meta['indices'].items()}
        meta.update(retained_even=n, retained_odd=n, parent_retained_even=ne, parent_retained_odd=no)
        out['metadata'] = meta
        return out

    def spectrum_centers(model):
        e = model['energy']
        w = np.arange(0.0, min(float(max(e)), 2.0) + GAMMA / 2, GAMMA / 2)
        z = discover_peaks(w, absorption(e, model['O_sigma'], w), 2)
        q = discover_peaks(w, absorption(e, model['O_epsilon'], w), 1)
        wp, yp = sampled_peak(e, model['O_sigma'], z[1])
        prime = fit_peak(wp, yp, z[1])
        return dict(sigma=float(z[0]), prime=prime['gap'], epsilon=float(q[0]))

    def alpha_scan(model):
        centers = spectrum_centers(model)
        w = np.linspace(centers['prime'] - 12 * GAMMA, centers['prime'] + 12 * GAMMA, 481)
        rows = []
        for alpha in np.linspace(-0.25, -0.15, 41):
            y = absorption(model['energy'], model['O_sigma'] + alpha * model['O_aux'], w)
            fitted = fit_peak(w, y, centers['prime'], fixed_center=centers['prime'])
            rows.append(dict(alpha=float(alpha), weight=fitted['weight'], relative_rms=fitted['relative_rms']))
        df = pd.DataFrame(rows)
        p = np.polynomial.polynomial.polyfit(df.alpha, df.weight, 2)
        optimum = -p[1] / (2 * p[2])
        if not -0.25 < optimum < -0.15 or p[2] <= 0:
            raise ValueError('No internal positive-curvature spectral minimum')
        return (float(optimum), df, centers)

    def frequency_estimate(energy, A, B, Q, first, output, normalization, eta):
        grid = response_grid(energy, A, B, Q, first, output, eta, halfwidth=4 * eta, points=9)
        return canonical_laurent_fit(grid['delta_first'], grid['delta_output'], grid['response'], eta, degree=4, ground_normalization=normalization)['C_extracted']

    def primary_result(model, alpha, steps=256, cycles=384, area=0.0025):
        fit, _ = calibrated_probe(model, spectrum_centers(model), alpha)
        cal = {k: fit[k] for k in ('gap_sigma', 'gap_epsilon', 'M_sigma', 'M_epsilon')}
        e = model['energy']
        spin = model['O_sigma'] + alpha * model['O_aux']
        q = model['O_epsilon']
        frequency = frequency_estimate(e, spin, spin, q, cal['gap_sigma'], cal['gap_epsilon'], cal['M_epsilon'] * cal['M_sigma'] ** 2, 0.002)
        signals, numerics, _ = propagate(e, spin, q, cal, cycles=cycles, area=area, steps=steps)
        pulse = signals[0] / signals[-1]
        quadratic = (signals[1] + signals[2]) / signals[-1]
        idx = metadata(model)['indices']
        direct = float((spin[idx['epsilon'], idx['sigma']] / spin[idx['sigma'], 0]).real)
        return dict(alpha=alpha, C_direct=direct, frequency_real=frequency.real, frequency_imag=frequency.imag, pulse_real=pulse.real, pulse_imag=pulse.imag, real_error=pulse.real - direct, complex_error=abs(pulse - direct), higher_real=(pulse - quadratic).real, higher_imag=(pulse - quadratic).imag, **cal, **numerics)

    def mixed_result(model, channel, steps=256, cycles=384, area=0.005):
        fits = calibrate_mixed_model(model)
        cal = fits[channel]
        local = dict(model)
        local['O_sigma_prime'] = fits['beta'] * model['O_sigma'] - model['O_aux']
        first = channel == 'epsilon_first'
        A = local['O_epsilon'] if first else local['O_sigma']
        B = local['O_sigma'] if first else local['O_epsilon']
        frequency = frequency_estimate(local['energy'], A, B, local['O_sigma_prime'], cal['gap_intermediate'], cal['gap_output'], float(np.real(cal['M_first'] * cal['M_middle'] * np.conjugate(cal['M_readout']))), 0.01 * fits['primary']['gap_output'])
        result = simulate_mixed_model(local, areas=(area,), channel=channel, cycles=cycles, ramp_cycles=6, steps_per_cycle=steps, sample_stride=64, calibration=cal)
        pulse = complex(np.asarray(result['C_full']).ravel()[0])
        quadratic = complex(np.asarray(result['C_second']).ravel()[0])
        idx = metadata(local)['indices']
        direct = float((local['O_sigma'][idx['sigma_prime'], idx['epsilon']] / local['O_sigma'][idx['sigma'], 0] if first else local['O_epsilon'][idx['sigma_prime'], idx['sigma']] / local['O_epsilon'][idx['epsilon'], 0]).real)
        return dict(C_direct=direct, frequency_real=frequency.real, frequency_imag=frequency.imag, pulse_real=pulse.real, pulse_imag=pulse.imag, real_error=pulse.real - direct, complex_error=abs(pulse - direct), higher_real=(pulse - quadratic).real, higher_imag=(pulse - quadratic).imag)
    return _Namespace(**locals())
_unit_tci_validation_calc = _define_tci_validation_calc()

# Original implementation: st_51_calc.py
def _define_st_51_calc():
    import sys
    sys.dont_write_bytecode = True
    from pathlib import Path
    import numpy as np
    import pandas as pd
    ising = _unit_st_49_calc
    mixed = _unit_mixed_model_calc
    linear = _unit_linear_calibration_calc
    tci = _unit_tci_validation_calc
    TFIC_LENGTHS = (20, 22, 24, 26)
    LENGTHS = range(6, 27, 2)
    WORKING_FIELD = 1.08387382
    G = 0.856
    FIXED_ALPHA = -0.19598
    OUTPUT = Path(__file__).with_name('st_51.csv')

    def primary_calibration(energy, spin, readout, sigma, epsilon):
        fs = linear.fit_peak(**linear.simulated_peak_scan(energy, spin[:, 0], energy[sigma]))
        fe = linear.fit_peak(**linear.simulated_peak_scan(energy, readout[:, 0], energy[epsilon]))
        return dict(gap_intermediate=fs['gap'], gap_output=fe['gap'], M_first=fs['amplitude'], M_middle=fs['amplitude'], M_readout=fe['amplitude'])

    def extract_frequency(samples, calibration):
        return mixed.canonical_laurent_fit(samples['delta_first'], samples['delta_output'], samples['response'], samples['eta'], ground_normalization=calibration['M_first'] * calibration['M_middle'] * calibration['M_readout'])['C_extracted']

    def extract_pulse(signal, reference):
        return complex(signal) / complex(reference)

    def measure(energy, A, B, Q, calibration, model=None, channel='primary', cycles=384, area=0.0025, steps=256, ramp=6):
        eta = 0.001 * min(calibration['gap_intermediate'], calibration['gap_output'] - calibration['gap_intermediate'])
        samples = mixed.response_grid(energy, A, B, Q, calibration['gap_intermediate'], calibration['gap_output'], eta, points=9)
        frequency = extract_frequency(samples, calibration)
        if model is not None:
            raw = mixed.simulate_mixed_model(model, (area,), cycles=cycles, ramp_cycles=ramp, steps_per_cycle=steps, sample_stride=16, channel=channel, calibration=calibration)
            pulse = extract_pulse(raw['s_full'][0], raw['K'][0])
        else:
            c = dict(gap_sigma=calibration['gap_intermediate'], gap_epsilon=calibration['gap_output'], M_sigma=calibration['M_first'], M_epsilon=calibration['M_readout'])
            signals, _, _ = tci.propagate(energy, A, Q, c, cycles=cycles, ramp_cycles=ramp, area=area, steps=steps)
            pulse = extract_pulse(signals[0], signals[3])
        return dict(frequency_real=frequency.real, frequency_imag=frequency.imag, pulse_real=pulse.real, pulse_imag=pulse.imag)

    def calculate():
        rows = []
        for family, lengths, j2, field in [('TFIC', TFIC_LENGTHS, 0.0, 1.0), ('NI', LENGTHS, 0.05, WORKING_FIELD)]:
            for L in lengths:
                orbits = ising.make_orbits(L)
                E, z, q, meta = ising.projected_model(L, j2, field, orbits, np.random.default_rng(2718), states_per_parity=64)
                ne = meta['retained_even']
                cal = primary_calibration(E, z, q, ne, 1)
                result = measure(E, z, z, q, cal, cycles=768, area=0.01, steps=128, ramp=8)
                rows.append(dict(model=family, L=L, channel='primary', **result, audit_direct=float((z[1, ne] / z[0, ne]).real)))
        for L in LENGTHS:
            model = mixed.build_mixed_model(L, g=G, states=10000 if L <= 12 else 96)
            cal = linear.calibrate_mixed_model(model)
            model['O_sigma_prime'] = cal['beta'] * model['O_sigma'] - model['O_aux']
            E = model['energy']
            z = model['O_sigma']
            q = model['O_epsilon']
            aux = model['O_aux']
            ix = model['metadata']['indices']
            s = ix['sigma']
            e = ix['epsilon']
            p = ix['sigma_prime']
            cases = [('primary', 0.0), ('aux_fixed', FIXED_ALPHA)]
            if L in (18, 26):
                cases.append(('aux_recalibrated', tci.alpha_scan(model)[0]))
            for channel, alpha in cases:
                probe = z + alpha * aux
                c = primary_calibration(E, probe, q, s, e)
                result = measure(E, probe, probe, q, c)
                rows.append(dict(model='TCI', L=L, channel=channel, alpha=alpha, **result, audit_direct=float((probe[e, s] / probe[0, s]).real)))
            for channel, A, B in [('epsilon_first', q, z), ('sigma_first', z, q)]:
                result = measure(E, A, B, model['O_sigma_prime'], cal[channel], model=model, channel=channel, area=0.005)
                direct = z[p, e] / z[s, 0] if channel == 'epsilon_first' else q[p, s] / q[e, 0]
                rows.append(dict(model='TCI', L=L, channel=channel, **result, audit_direct=float(direct.real)))
        return pd.DataFrame(rows)
    return _Namespace(**locals())
_unit_st_51_calc = _define_st_51_calc()

def calculate():
    data=_unit_st_51_calc.calculate()
    data['frequency_complex_error']=np.hypot(data.frequency_real-data.audit_direct,data.frequency_imag)
    data['pulse_real_error']=(data.pulse_real-data.audit_direct).abs()
    data['pulse_complex_error']=np.hypot(data.pulse_real-data.audit_direct,data.pulse_imag)
    cases=(('TFIC','primary','Integrable Ising'),('NI','primary','Nonintegrable Ising at h_star'),
           ('TCI','primary','TCI longitudinal'),('TCI','aux_fixed','TCI fixed auxiliary'),
           ('TCI','epsilon_first','TCI mixed epsilon first'),('TCI','sigma_first','TCI mixed sigma first'),
           ('TCI','aux_recalibrated','TCI recalibrated auxiliary'))
    rows=[]
    for model,channel,series in cases:
        group=data[(data.model==model)&(data.channel==channel)]
        if group.empty:raise ValueError(f'Missing pipeline series: {model}/{channel}')
        rows.append(dict(model=model,channel=channel,series=series,cases=len(group),
            frequency_complex_error=float(group.frequency_complex_error.max()),
            pulse_real_error=float(group.pulse_real_error.max()),
            pulse_complex_error=float(group.pulse_complex_error.max())))
    return pd.DataFrame(rows)

OUTPUT=Path(__file__).with_name('st_18.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
