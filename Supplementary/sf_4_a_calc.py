"""Supplementary Fig. S4(a): Original 96-cycle Ising/nonintegrable/TCI imaginary-quadrature series; model-specific columns are null in other branches.
Self-contained calculation: all project-specific functions are included below.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from types import SimpleNamespace as _Namespace
import numpy as np
import pandas as pd

# Original implementation: st_1_calc.py
def _define_st_1_calc():
    from pathlib import Path
    import sys
    sys.dont_write_bytecode = True
    import numpy as np
    import pandas as pd
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh
    OUTPUT = Path(__file__).with_name('st_1.csv')
    LENGTHS = range(6, 27, 2)
    J1 = 1.0
    STATES_PER_PARITY = 64
    EIGEN_TOLERANCE = 1e-11
    ORBIT_BATCH = 1 << 20
    ROW_BATCH = 1 << 15

    def exact_source_norms(length):
        correlations = [1.0]
        for distance in range(1, int(length)):
            i, j = np.indices((distance, distance))
            correlations.append(float(np.linalg.det(1 / (length * np.sin(np.pi * (i - j + 0.5) / length)))))
        return (sum(correlations) / length, 4.0 / length)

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
        spin_source = magnetization[odd_allowed] * even_v[odd_allowed, 0]
        sigma_source_norm2 = float(spin_source @ spin_source)
        energy_source = (diagonal + even_e[0] / field) * even_v[:, 0] / length
        energy_source -= even_v[:, 0] * float(even_v[:, 0] @ energy_source)
        epsilon_source_norm2 = float(energy_source @ energy_source)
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
        static = dict(ground_energy=even_e[0], gap_sigma=gap_sigma, gap_epsilon=gap_epsilon, M_sigma=m_sigma, M_epsilon=m_epsilon, B_epsilon_sigma=bridge[1, 0], C_direct=bridge[1, 0] / m_sigma, dimension_even=dimension_even, dimension_odd=dimension_odd, retained_even=ne, retained_odd=no, spectral_cutoff_even=energy[ne - 1], spectral_cutoff_odd=energy[-1], eigen_residual=max(residual_even, residual_odd), sigma_source_norm2=sigma_source_norm2, epsilon_source_norm2=epsilon_source_norm2, f_sigma=m_sigma ** 2 / sigma_source_norm2, f_epsilon=m_epsilon ** 2 / epsilon_source_norm2)
        return (energy, spin, readout, static)

    def calculate_fresh(lengths=LENGTHS):
        rows = []
        for length in lengths:
            orbits = make_orbits(int(length))
            _, _, _, p = projected_model(int(length), 0.0, 1.0, orbits, np.random.default_rng(2718), states_per_parity=4)
            ns, ne = exact_source_norms(length)
            if not np.allclose([p['sigma_source_norm2'], p['epsilon_source_norm2']], [ns, ne], rtol=1e-08, atol=1e-11):
                raise RuntimeError('Full-basis and exact source norms disagree')
            rows.append(dict(L=length, x_sigma=length * p['gap_sigma'] / (4 * np.pi), x_epsilon=length * p['gap_epsilon'] / (4 * np.pi), M_sigma=p['M_sigma'], M_epsilon=p['M_epsilon'], f_sigma=p['f_sigma'], f_epsilon=p['f_epsilon'], C_direct=p['C_direct']))
        return pd.DataFrame(rows)

    def calculate(lengths=LENGTHS):
        return calculate_fresh(lengths)

    def static_window_audit(static=None):
        static = calculate() if static is None else static
        rows = []
        for powers in [(1,), (2,), (3,), (1, 2), (2, 4)]:
            intercepts = []
            for lower in [6, 8, 10, 12]:
                points = static.loc[static.L >= lower]
                lengths = points.L.to_numpy(dtype=float)
                values = points.C_direct.to_numpy()
                design = np.column_stack([np.ones(len(lengths)), *(lengths ** (-p) for p in powers)])
                norms = np.linalg.norm(design, axis=0)
                coefficients = np.linalg.lstsq(design / norms, values, rcond=None)[0] / norms
                intercepts.append(coefficients[0])
                if lower == 6:
                    n, p = design.shape
                    residual = values - design @ coefficients
                    rss = residual @ residual
                    aicc = n * np.log(rss / n) + 2 * p + 2 * p * (p + 1) / (n - p - 1)
            rows.append({'powers': '+'.join(map(str, powers)), 'window_L_min': 6, 'window_L_min_max': 12, 'C_infinity_min': min(intercepts), 'C_infinity_max': max(intercepts), 'AIC_score_L6': aicc})
        return pd.DataFrame(rows)

    def normalization_audit(static=None):
        static = calculate() if static is None else static
        base = static.iloc[0]
        base_residue = base.M_epsilon * base.M_sigma ** 2 * base.C_direct
        rows = []
        for point in static.itertuples(index=False):
            length = int(point.L)
            exact = 4 * np.cos(np.pi / (2 * length)) / length
            ds = point.M_sigma / base.M_sigma / (length / 6) ** (-1 / 8) - 1
            de = point.M_epsilon / base.M_epsilon / (length / 6) ** (-1) - 1
            residue = point.M_epsilon * point.M_sigma ** 2 * point.C_direct
            dr = residue / base_residue / (length / 6) ** (-1.25) - 1
            row = {'L': length, 'energy_leg_exact': exact, 'energy_leg_exact_difference': point.M_epsilon - exact, 'connected_energy_source_norm': 4 / length, 'multiplicative_bias_identity_error': (1 + de) * (1 + ds) ** 2 * point.C_direct / base.C_direct - (1 + dr)}
            normalized = point.M_epsilon * point.C_direct * point.M_sigma ** 2 / (point.M_epsilon * point.M_sigma ** 2)
            row['three_point_normalized_ratio'] = normalized
            row['external_leg_identity_error'] = abs(normalized - point.C_direct)
            rows.append(row)
        return pd.DataFrame(rows)
    return _Namespace(**locals())
_unit_st_1_calc = _define_st_1_calc()

# Original implementation: pulse_calc.py
def _define_pulse_calc():
    import sys
    sys.dont_write_bytecode = True
    import math
    from itertools import groupby
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    make_orbits = _unit_st_1_calc.make_orbits
    projected_model = _unit_st_1_calc.projected_model

    def build_model(length, j2=0.05, field=1.08385, states_per_parity=64):
        orbits = make_orbits(int(length))
        energy, spin, readout, static = projected_model(int(length), j2, field, orbits, np.random.default_rng(2718), states_per_parity=states_per_parity)
        return SimpleNamespace(energies=energy, O_sigma=spin, O_epsilon_connected=readout, gap_sigma=static['gap_sigma'], gap_epsilon=static['gap_epsilon'], M_sigma=static['M_sigma'], M_epsilon=static['M_epsilon'], C_direct=static['C_direct'], static=static, length=int(length), j2=j2, field=field)

    def forward_pulse(model, *, cycles=32, area=0.02, steps=128, ramp=8, phi1=0.0, phi2=0.0, di=0.0, do=0.0, gamma=0.0, quadrature_stride=1, envelope_scale=1.0, phase_offset=0.0, drift1=0.0, drift2=0.0):
        omega1 = model.gap_sigma + di
        omega_lock = model.gap_epsilon + do
        omega2 = omega_lock - omega1
        if min(omega1, omega2, omega_lock) <= 0:
            raise ValueError('Drive and readout frequencies must be positive')
        if cycles <= 0 or ramp < 0 or steps < 16 or (quadrature_stride < 1):
            raise ValueError('Invalid pulse duration or integration settings')
        period = 2 * np.pi / omega_lock
        t_ramp, t_measure = (ramp * period, cycles * period)
        t_total = t_ramp + t_measure
        n_steps = max(4, round((cycles + ramp) * steps))
        dt, amplitude = (t_total / n_steps, area / t_total)
        energies = np.asarray(model.energies)
        state = np.zeros((len(energies), 4), dtype=complex)
        state[0] = 1
        sigma = np.zeros(4, dtype=complex)
        epsilon = np.zeros(4, dtype=complex)
        phases1 = np.array([0, np.pi, 0, np.pi]) + phi1
        phases2 = np.array([0, 0, np.pi, np.pi]) + phi2
        signs = np.array([1, -1, -1, 1]) / 4
        times, signals, kernels = ([], [], [])
        max_norm_error = 0.0

        def rhs(t, psi, cs, ce):
            phase = np.exp(-1j * energies * t)
            envelope = 1.0 if t_ramp <= 0 or t >= t_ramp else np.sin(np.pi * t / (2 * t_ramp)) ** 2
            field = amplitude * envelope * (np.cos(omega1 * t + phases1) + np.cos(omega2 * t + phases2))
            actual_field = amplitude * envelope * envelope_scale * (np.cos((omega1 + drift1) * t + phases1 + phase_offset) + np.cos((omega2 + drift2) * t + phases2))
            dpsi = -1j * phase.conj()[:, None] * (model.O_sigma @ (phase[:, None] * psi)) * actual_field
            dcs = -1j * field * model.M_sigma * np.exp(1j * model.gap_sigma * t)
            dce = -1j * field * model.M_sigma * np.exp(1j * (model.gap_epsilon - model.gap_sigma) * t) * cs
            return (dpsi, dcs, dce)
        for step in range(n_steps + 1):
            t = step * dt
            if step >= round(ramp * steps):
                psi = np.exp(-1j * energies * t)[:, None] * state
                signals.append(np.sum(psi.conj() * (model.O_epsilon_connected @ psi), axis=0).real @ signs)
                kernels.append(2 * model.M_epsilon * (np.exp(-1j * model.gap_epsilon * t) * epsilon).real @ signs)
                times.append(t)
            if step == n_steps:
                break
            k1 = rhs(t, state, sigma, epsilon)
            k2 = rhs(t + dt / 2, state + dt * k1[0] / 2, sigma + dt * k1[1] / 2, epsilon + dt * k1[2] / 2)
            k3 = rhs(t + dt / 2, state + dt * k2[0] / 2, sigma + dt * k2[1] / 2, epsilon + dt * k2[2] / 2)
            k4 = rhs(t + dt, state + dt * k3[0], sigma + dt * k3[1], epsilon + dt * k3[2])
            state += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            sigma += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            epsilon += dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            norms = np.sum(abs(state) ** 2, axis=0)
            if not np.isfinite(norms).all() or np.any(norms <= 0):
                raise FloatingPointError('Invalid propagated state norm')
            max_norm_error = max(max_norm_error, float(np.max(abs(norms - 1))))
            state /= np.sqrt(norms)
        times = np.asarray(times)[::quadrature_stride]
        signal = np.asarray(signals)[::quadrature_stride]
        kernel = np.asarray(kernels)[::quadrature_stride]
        weights = np.exp(-gamma * (times - t_ramp))
        lockin = weights * np.exp(-1j * omega_lock * times)
        normalization = np.trapezoid(weights, times)
        numerator = 2 * np.trapezoid(signal * lockin, times) / normalization
        denominator = 2 * np.trapezoid(kernel * lockin, times) / normalization
        if abs(denominator) == 0:
            raise ValueError('The unit-coefficient reference vanishes')
        return {'numerator': numerator, 'denominator': denominator, 'estimate': numerator / denominator, 'max_norm_error': max_norm_error}

    def pulse_scan(settings):

        def model_key(item):
            _, p = item
            return (int(p['L']), float(p['J2']), float(p['h']), int(p['n']), p.get('projection', 'q0'))
        rows = []
        for key, group in groupby(sorted(enumerate(settings), key=model_key), key=model_key):
            length, j2, field, states, projection = key
            model = build_full_parity_model(length, j2, field, states) if projection == 'full_parity' else build_model(length, j2, field, states)
            for index, settings_row in group:
                p = dict(settings_row)
                cycles = p.get('cycles', 32)
                ramp = p.get('ramp', 8)
                area = p.get('area', 0.02)
                resolution = model.gap_epsilon / cycles
                di = p.get('intermediate_detuning_units', 0.0) * resolution
                do = p.get('output_detuning_units', 0.0) * resolution
                gamma = p.get('gamma_units', 0.0) * resolution
                result = forward_pulse(model, cycles=cycles, area=area, ramp=ramp, steps=p.get('steps', 128), phi1=p.get('phi1', 0.0), phi2=p.get('phi2', 0.0), di=di, do=do, gamma=gamma, quadrature_stride=p.get('quadrature_stride', 1), envelope_scale=p.get('envelope_scale', 1.0), phase_offset=p.get('phase_offset', 0.0))
                period = 2 * np.pi / (model.gap_epsilon + do)
                duration = (ramp + cycles) * period
                numerator, denominator = (result['numerator'], result['denominator'])
                estimate = result['estimate']
                p.update(intermediate_detuning=di, output_detuning=do, gamma=gamma, T_measure=cycles * period, resolution=2 * np.pi / (cycles * period), lambda_value=area / duration, actual_envelope_area=area * (cycles + ramp / 2) / (cycles + ramp), C_direct=model.C_direct, C_real=estimate.real, C_imag=estimate.imag, error_real=estimate.real - model.C_direct, error_complex=abs(estimate - model.C_direct), numerator_real=numerator.real, numerator_imag=numerator.imag, denominator_real=denominator.real, denominator_imag=denominator.imag, max_norm_error=result['max_norm_error'], spectral_cutoff_even=model.static['spectral_cutoff_even'], spectral_cutoff_odd=model.static['spectral_cutoff_odd'], target_gap=model.gap_epsilon)
                rows.append((index, p))
        return pd.DataFrame((row for _, row in sorted(rows)))

    def ising_bit_z(state, site):
        return 1 if state >> site & 1 == 0 else -1

    def ising_parity_representatives(L):
        mask = (1 << L) - 1
        reps = []
        index = {}
        for s in range(1 << L):
            fs = s ^ mask
            if s < fs:
                index[s] = len(reps)
                index[fs] = len(reps)
                reps.append(s)
        return (np.asarray(reps, dtype=np.int64), index, mask)

    def ising_z_avg(state, L):
        return sum((ising_bit_z(state, r) for r in range(L))) / float(L)

    def ising_zz_avg(state, L):
        return sum((ising_bit_z(state, r) * ising_bit_z(state, (r + 1) % L) for r in range(L))) / float(L)

    def ising_target_index_and_sign(t, parity, index, mask):
        ft = t ^ mask
        rep = t if t < ft else ft
        sign = 1.0 if t == rep else float(parity)
        return (index[rep], sign)

    def ising_build_x_average_sector(L, parity, reps, index, mask):
        rows = []
        cols = []
        data = []
        amp = 1.0 / float(L)
        for col, s0 in enumerate(reps):
            s = int(s0)
            for r in range(L):
                row, sign = ising_target_index_and_sign(s ^ 1 << r, parity, index, mask)
                rows.append(row)
                cols.append(col)
                data.append(amp * sign)
        out = sp.coo_matrix((data, (rows, cols)), shape=(len(reps), len(reps)), dtype=np.float64).tocsr()
        out.sum_duplicates()
        return out

    def ising_build_tfim_sector(L, parity, reps, index, mask, J, h):
        zz_diag = np.asarray([-J * L * ising_zz_avg(int(s), L) for s in reps], dtype=np.float64)
        x_sum = L * ising_build_x_average_sector(L, parity, reps, index, mask)
        return (sp.diags(zz_diag, format='csr') - h * x_sum).tocsr()

    def ising_build_oepsilon_standard_sector(L, parity, reps, index, mask):
        zz_diag = np.asarray([ising_zz_avg(int(s), L) for s in reps], dtype=np.float64)
        x_avg = ising_build_x_average_sector(L, parity, reps, index, mask)
        return (sp.diags(zz_diag, format='csr') - x_avg).tocsr()

    def ising_osigma_bridge_diag(L, reps):
        return np.asarray([ising_z_avg(int(s), L) for s in reps], dtype=np.float64)

    def ising_low_eigenpairs(H, n_low, dense_cutoff_dim, eigsh_tol):
        dim = H.shape[0]
        n = min(max(2, n_low), dim)
        if dim <= dense_cutoff_dim or n >= dim - 1:
            evals, evecs = np.linalg.eigh(H.toarray())
            return (np.asarray(evals[:n]), np.asarray(evecs[:, :n]), 'dense')
        k = min(n, dim - 2)
        grid = np.arange(dim, dtype=np.float64)
        v0 = np.cos(0.137 * grid) + np.sin(0.071 * grid)
        v0_norm = np.linalg.norm(v0)
        if v0_norm > 0:
            v0 = v0 / v0_norm
        evals, evecs = spla.eigsh(H, k=k, which='SA', tol=eigsh_tol, maxiter=300000, ncv=min(dim, max(4 * k + 1, 24)), v0=v0)
        order = np.argsort(evals)
        return (np.asarray(evals[order]), np.asarray(evecs[:, order]), 'eigsh')

    def ising_choose_sigma_index_and_fix_phase(psi0, evecs_odd, osig_diag):
        source = osig_diag * psi0
        amps = np.asarray([np.vdot(evecs_odd[:, n], source) for n in range(evecs_odd.shape[1])])
        weights = np.abs(amps) ** 2
        idx = int(np.argmax(weights))
        amp = np.vdot(evecs_odd[:, idx], source)
        if amp.real < 0.0:
            evecs_odd[:, idx] *= -1.0
            amp = -amp
        if abs(amp.imag) > 1e-08:
            raise RuntimeError(f'unexpected complex sigma matrix element {amp}')
        total_connected_weight = float(np.vdot(source, source).real)
        target_projector_fraction = float(weights[idx] / total_connected_weight) if total_connected_weight > 0.0 else 0.0
        return (idx, float(amp.real), target_projector_fraction)

    def ising_choose_epsilon_index_and_fix_phase(psi0, evecs_even, Oeps_even):
        raw_source = Oeps_even @ psi0
        ground_component = np.vdot(psi0, raw_source)
        source = raw_source - ground_component * psi0
        amps = np.asarray([np.vdot(evecs_even[:, n], source) for n in range(evecs_even.shape[1])])
        weights = np.abs(amps) ** 2
        idx = int(max(range(1, evecs_even.shape[1]), key=lambda n: weights[n]))
        amp = np.vdot(evecs_even[:, idx], raw_source)
        if amp.real < 0.0:
            evecs_even[:, idx] *= -1.0
            amp = -amp
        if abs(amp.imag) > 1e-08:
            raise RuntimeError(f'unexpected complex epsilon matrix element {amp}')
        total_connected_weight = float(np.vdot(source, source).real)
        target_projector_fraction = float(weights[idx] / total_connected_weight) if total_connected_weight > 0.0 else 0.0
        return (idx, float(amp.real), target_projector_fraction)

    def build_ising_model(L, J, h, n_low, dense_cutoff_dim, eigsh_tol):
        reps, index, mask = ising_parity_representatives(L)
        H_even = ising_build_tfim_sector(L, +1, reps, index, mask, J, h)
        H_odd = ising_build_tfim_sector(L, -1, reps, index, mask, J, h)
        evals_even, evecs_even, solver_even = ising_low_eigenpairs(H_even, n_low, dense_cutoff_dim, eigsh_tol)
        evals_odd, evecs_odd, solver_odd = ising_low_eigenpairs(H_odd, n_low, dense_cutoff_dim, eigsh_tol)
        evecs_even = np.array(evecs_even, copy=True)
        evecs_odd = np.array(evecs_odd, copy=True)
        E0 = float(evals_even[0])
        psi0 = evecs_even[:, 0]
        osig_diag = ising_osigma_bridge_diag(L, reps)
        Oeps_even = ising_build_oepsilon_standard_sector(L, +1, reps, index, mask)
        Oeps_odd = ising_build_oepsilon_standard_sector(L, -1, reps, index, mask)
        sigma_idx, M_sigma, sigma_target_fraction = ising_choose_sigma_index_and_fix_phase(psi0, evecs_odd, osig_diag)
        epsilon_idx, M_epsilon, epsilon_target_fraction = ising_choose_epsilon_index_and_fix_phase(psi0, evecs_even, Oeps_even)
        psi0 = evecs_even[:, 0]
        M_sigma = float(np.vdot(evecs_odd[:, sigma_idx], osig_diag * psi0).real)
        M_epsilon = float(np.vdot(evecs_even[:, epsilon_idx], Oeps_even @ psi0).real)
        Ne = evecs_even.shape[1]
        No = evecs_odd.shape[1]
        S_even_odd = np.empty((Ne, No), dtype=np.complex128)
        for m in range(Ne):
            left = evecs_even[:, m]
            for n in range(No):
                S_even_odd[m, n] = np.vdot(left, osig_diag * evecs_odd[:, n])
        O_sigma = np.zeros((Ne + No, Ne + No), dtype=np.complex128)
        O_sigma[:Ne, Ne:] = S_even_odd
        O_sigma[Ne:, :Ne] = S_even_odd.conj().T
        Eps_even_low = evecs_even.conj().T @ (Oeps_even @ evecs_even)
        Eps_odd_low = evecs_odd.conj().T @ (Oeps_odd @ evecs_odd)
        O_epsilon = np.zeros((Ne + No, Ne + No), dtype=np.complex128)
        O_epsilon[:Ne, :Ne] = Eps_even_low
        O_epsilon[Ne:, Ne:] = Eps_odd_low
        O_epsilon_connected = O_epsilon - Eps_even_low[0, 0] * np.eye(Ne + No, dtype=np.complex128)
        B = float(S_even_odd[epsilon_idx, sigma_idx].real)
        if abs(S_even_odd[epsilon_idx, sigma_idx].imag) > 1e-08:
            raise RuntimeError(f'unexpected complex target middle matrix element {S_even_odd[epsilon_idx, sigma_idx]}')
        gap_sigma = float(evals_odd[sigma_idx] - E0)
        gap_epsilon = float(evals_even[epsilon_idx] - E0)
        omega2 = gap_epsilon - gap_sigma
        v = 2.0 * J
        x_sigma = L * gap_sigma / (2.0 * math.pi * v)
        x_epsilon = L * gap_epsilon / (2.0 * math.pi * v)
        return SimpleNamespace(L=L, J=J, h=h, n_low_even=Ne, n_low_odd=No, dim_even_sector=H_even.shape[0], dim_odd_sector=H_odd.shape[0], solver_even=solver_even, solver_odd=solver_odd, E0=E0, gap_sigma=gap_sigma, gap_epsilon=gap_epsilon, omega1=gap_sigma, omega2=omega2, omega_sum=gap_epsilon, x_sigma=float(x_sigma), x_epsilon=float(x_epsilon), sigma_index_odd=sigma_idx, epsilon_index_even=epsilon_idx, M_sigma=float(M_sigma), M_epsilon=float(M_epsilon), B_epsilon_sigma=B, C_hat_static=float(B / M_sigma), sigma_target_projector_fraction=float(sigma_target_fraction), epsilon_target_projector_fraction=float(epsilon_target_fraction), energies=np.concatenate([evals_even - E0, evals_odd - E0]).astype(np.float64), O_sigma=O_sigma, O_epsilon_connected=O_epsilon_connected)

    def ising_make_time_grid(omega_sum, measurement_cycles, ramp_cycles, steps_per_cycle):
        period_sum = 2.0 * math.pi / omega_sum
        T_ramp = float(ramp_cycles) * period_sum
        T_measure = float(measurement_cycles) * period_sum
        T_total = T_ramp + T_measure
        dt_initial = period_sum / float(steps_per_cycle)
        n_steps = int(round(T_total / dt_initial))
        n_steps = max(n_steps, 4)
        dt = T_total / n_steps
        return SimpleNamespace(omega_sum=float(omega_sum), period_sum=float(period_sum), ramp_cycles=float(ramp_cycles), measurement_cycles=float(measurement_cycles), steps_per_cycle=int(steps_per_cycle), T_ramp=float(T_ramp), T_measure=float(T_measure), T_total=float(T_total), dt=float(dt), n_steps=int(n_steps))

    def ising_ramp_envelope(t, T_ramp):
        if T_ramp <= 0.0 or t >= T_ramp:
            return 1.0
        return math.sin(0.5 * math.pi * t / T_ramp) ** 2

    def ising_drive_value(model, grid, t, lambda1, lambda2, phi1, phi2):
        env = ising_ramp_envelope(t, grid.T_ramp)
        return env * (lambda1 * math.cos(model.omega1 * t + phi1) + lambda2 * math.cos(model.omega2 * t + phi2))

    def ising_lockin_full(model, grid, lambda1, lambda2, phi1, phi2, return_norm_error=False):
        energies = model.energies
        O_sigma = model.O_sigma
        O_epsilon = model.O_epsilon_connected
        dim = energies.shape[0]
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0 + 0j
        acc = 0.0 + 0j
        prev_val = None
        prev_t = None

        def rhs(t, y):
            f = ising_drive_value(model, grid, t, lambda1, lambda2, phi1, phi2)
            return -1j * (energies * y + f * (O_sigma @ y))
        for k in range(grid.n_steps + 1):
            t = k * grid.dt
            signal = float(np.vdot(psi, O_epsilon @ psi).real)
            if t >= grid.T_ramp:
                val = signal * np.exp(-1j * model.omega_sum * t)
                if prev_val is not None and prev_t is not None:
                    acc += 0.5 * (val + prev_val) * (t - prev_t)
                prev_val = complex(val)
                prev_t = t
            if k == grid.n_steps:
                break
            k1 = rhs(t, psi)
            k2 = rhs(t + 0.5 * grid.dt, psi + 0.5 * grid.dt * k1)
            k3 = rhs(t + 0.5 * grid.dt, psi + 0.5 * grid.dt * k2)
            k4 = rhs(t + grid.dt, psi + grid.dt * k3)
            psi = psi + grid.dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            norm = np.linalg.norm(psi)
            if norm == 0.0 or not np.isfinite(norm):
                raise FloatingPointError('time evolution produced a non-finite state')
            psi = psi / norm
        lock = 2.0 * acc / grid.T_measure
        norm_error = abs(float(np.vdot(psi, psi).real) - 1.0)
        if return_norm_error:
            return (complex(lock), float(norm_error))
        return complex(lock)

    def ising_phase_cycled_cross(lockin, model, grid, lambda1, lambda2, phi1, phi2):
        return (lockin(model, grid, lambda1, lambda2, phi1, phi2) - lockin(model, grid, lambda1, lambda2, phi1 + math.pi, phi2) - lockin(model, grid, lambda1, lambda2, phi1, phi2 + math.pi) + lockin(model, grid, lambda1, lambda2, phi1 + math.pi, phi2 + math.pi)) / 4.0

    def parity_z_average(state, L):
        return sum((ising_bit_z(state, r) for r in range(L))) / float(L)

    def parity_zz_average(state, L, distance):
        return sum((ising_bit_z(state, r) * ising_bit_z(state, (r + distance) % L) for r in range(L))) / float(L)

    def parity_build_x_average_sector(L, parity, reps, index, mask):
        rows = []
        cols = []
        data = []
        amp = 1.0 / float(L)
        for col, state0 in enumerate(reps):
            state = int(state0)
            for r in range(L):
                row, sign = ising_target_index_and_sign(state ^ 1 << r, parity, index, mask)
                rows.append(row)
                cols.append(col)
                data.append(amp * sign)
        out = sp.coo_matrix((data, (rows, cols)), shape=(len(reps), len(reps)), dtype=np.float64).tocsr()
        out.sum_duplicates()
        return out

    def parity_build_hamiltonian_sector(L, parity, reps, index, mask, J1, J2, h):
        diag = np.asarray([-J1 * L * parity_zz_average(int(state), L, 1) - J2 * L * parity_zz_average(int(state), L, 2) for state in reps], dtype=np.float64)
        x_sum = L * parity_build_x_average_sector(L, parity, reps, index, mask)
        return (sp.diags(diag, format='csr') - h * x_sum).tocsr()

    def parity_build_oepsilon_standard_sector(L, parity, reps, index, mask):
        zz_diag = np.asarray([parity_zz_average(int(state), L, 1) for state in reps], dtype=np.float64)
        x_avg = parity_build_x_average_sector(L, parity, reps, index, mask)
        return (sp.diags(zz_diag, format='csr') - x_avg).tocsr()

    def parity_osigma_bridge_diag(L, reps):
        return np.asarray([parity_z_average(int(state), L) for state in reps], dtype=np.float64)

    def parity_low_eigenpairs(H, n_low, dense_cutoff_dim, eigsh_tol):
        dim = H.shape[0]
        if n_low < 2:
            raise ValueError('n_low must be at least 2')
        n = min(n_low, dim)
        if dim <= dense_cutoff_dim or n >= dim - 1:
            evals, evecs = np.linalg.eigh(H.toarray())
            return (np.asarray(evals[:n], dtype=np.float64), np.asarray(evecs[:, :n], dtype=np.float64), 'dense', n == dim)
        k = min(n, dim - 2)
        grid = np.arange(dim, dtype=np.float64)
        v0 = np.cos(0.137 * grid) + np.sin(0.071 * grid)
        v0 /= np.linalg.norm(v0)
        evals, evecs = spla.eigsh(H, k=k, which='SA', tol=eigsh_tol, maxiter=300000, ncv=min(dim, max(4 * k + 1, 24)), v0=v0)
        order = np.argsort(evals)
        return (np.asarray(evals[order], dtype=np.float64), np.asarray(evecs[:, order], dtype=np.float64), 'eigsh', False)

    def parity_choose_sigma_and_fix_phase(psi0, evecs_odd, osigma_diag):
        source = osigma_diag * psi0
        amps = np.asarray([np.vdot(evecs_odd[:, n], source) for n in range(evecs_odd.shape[1])], dtype=np.complex128)
        weights = np.abs(amps) ** 2
        idx = int(np.argmax(weights))
        amp = np.vdot(evecs_odd[:, idx], source)
        if amp.real < 0.0:
            evecs_odd[:, idx] *= -1.0
            amp = -amp
        if abs(amp.imag) > 1e-08:
            raise RuntimeError(f'unexpected complex sigma amplitude: {amp}')
        total_connected_weight = float(np.vdot(source, source).real)
        target_projector_fraction = float(weights[idx] / total_connected_weight) if total_connected_weight > 0.0 else 0.0
        return (idx, float(amp.real), target_projector_fraction)

    def parity_choose_epsilon_and_fix_phase(psi0, evecs_even, Oepsilon_even):
        raw_source = Oepsilon_even @ psi0
        connected_source = raw_source - np.vdot(psi0, raw_source) * psi0
        amps = np.asarray([np.vdot(evecs_even[:, n], connected_source) for n in range(evecs_even.shape[1])], dtype=np.complex128)
        weights = np.abs(amps) ** 2
        if evecs_even.shape[1] <= 1:
            raise RuntimeError('at least one excited even state is required')
        idx = int(max(range(1, evecs_even.shape[1]), key=lambda n: weights[n]))
        amp = np.vdot(evecs_even[:, idx], raw_source)
        if amp.real < 0.0:
            evecs_even[:, idx] *= -1.0
            amp = -amp
        if abs(amp.imag) > 1e-08:
            raise RuntimeError(f'unexpected complex epsilon amplitude: {amp}')
        total_connected_weight = float(np.vdot(connected_source, connected_source).real)
        target_projector_fraction = float(weights[idx] / total_connected_weight) if total_connected_weight > 0.0 else 0.0
        return (idx, float(amp.real), target_projector_fraction)

    def parity_build_projected_model(L, J1, J2, h, n_low, dense_cutoff_dim, eigsh_tol):
        reps, index, mask = ising_parity_representatives(L)
        H_even = parity_build_hamiltonian_sector(L, +1, reps, index, mask, J1, J2, h)
        H_odd = parity_build_hamiltonian_sector(L, -1, reps, index, mask, J1, J2, h)
        evals_even, evecs_even, solver_even, complete_even = parity_low_eigenpairs(H_even, n_low, dense_cutoff_dim, eigsh_tol)
        evals_odd, evecs_odd, solver_odd, complete_odd = parity_low_eigenpairs(H_odd, n_low, dense_cutoff_dim, eigsh_tol)
        evecs_even = np.array(evecs_even, copy=True)
        evecs_odd = np.array(evecs_odd, copy=True)
        E0 = float(evals_even[0])
        psi0 = evecs_even[:, 0]
        osigma_diag = parity_osigma_bridge_diag(L, reps)
        Oepsilon_even = parity_build_oepsilon_standard_sector(L, +1, reps, index, mask)
        Oepsilon_odd = parity_build_oepsilon_standard_sector(L, -1, reps, index, mask)
        sigma_idx, _, sigma_target_fraction = parity_choose_sigma_and_fix_phase(psi0, evecs_odd, osigma_diag)
        epsilon_idx, _, epsilon_target_fraction = parity_choose_epsilon_and_fix_phase(psi0, evecs_even, Oepsilon_even)
        psi0 = evecs_even[:, 0]
        M_sigma = float(np.vdot(evecs_odd[:, sigma_idx], osigma_diag * psi0).real)
        M_epsilon = float(np.vdot(evecs_even[:, epsilon_idx], Oepsilon_even @ psi0).real)
        if M_sigma <= 0.0 or M_epsilon <= 0.0:
            raise RuntimeError('phase fixing failed to make linear amplitudes positive')
        Ne = evecs_even.shape[1]
        No = evecs_odd.shape[1]
        bridge = np.empty((Ne, No), dtype=np.complex128)
        for m in range(Ne):
            left = evecs_even[:, m]
            for n in range(No):
                bridge[m, n] = np.vdot(left, osigma_diag * evecs_odd[:, n])
        O_sigma = np.zeros((Ne + No, Ne + No), dtype=np.complex128)
        O_sigma[:Ne, Ne:] = bridge
        O_sigma[Ne:, :Ne] = bridge.conj().T
        epsilon_even_low = evecs_even.conj().T @ (Oepsilon_even @ evecs_even)
        epsilon_odd_low = evecs_odd.conj().T @ (Oepsilon_odd @ evecs_odd)
        O_epsilon = np.zeros((Ne + No, Ne + No), dtype=np.complex128)
        O_epsilon[:Ne, :Ne] = epsilon_even_low
        O_epsilon[Ne:, Ne:] = epsilon_odd_low
        O_epsilon_connected = O_epsilon - epsilon_even_low[0, 0] * np.eye(Ne + No, dtype=np.complex128)
        middle = bridge[epsilon_idx, sigma_idx]
        if abs(middle.imag) > 1e-08:
            raise RuntimeError(f'unexpected complex target middle matrix element: {middle}')
        B = float(middle.real)
        C_direct = float(B / M_sigma)
        gap_sigma = float(evals_odd[sigma_idx] - E0)
        gap_epsilon = float(evals_even[epsilon_idx] - E0)
        if gap_sigma <= 0.0 or gap_epsilon <= gap_sigma:
            raise RuntimeError(f'invalid target gaps for L={L}: E_sigma={gap_sigma}, E_epsilon={gap_epsilon}')
        return SimpleNamespace(L=L, J1=J1, J2=J2, h=h, n_even=Ne, n_odd=No, dim_even_sector=H_even.shape[0], dim_odd_sector=H_odd.shape[0], complete_spectrum=bool(complete_even and complete_odd), solver_even=solver_even, solver_odd=solver_odd, E0=E0, gap_sigma=gap_sigma, gap_epsilon=gap_epsilon, gap_ratio=float(gap_epsilon / gap_sigma), sigma_index_odd=sigma_idx, epsilon_index_even=epsilon_idx, M_sigma=M_sigma, M_epsilon=M_epsilon, B_epsilon_sigma_audit_only=B, C_direct_audit_only=C_direct, sigma_target_projector_fraction=sigma_target_fraction, epsilon_target_projector_fraction=epsilon_target_fraction, energies=np.concatenate([evals_even - E0, evals_odd - E0]).astype(np.float64), O_sigma=O_sigma, O_epsilon_connected=O_epsilon_connected)

    def build_full_parity_model(length, j2=0.05, field=1.0825, states_per_parity=20):
        model = parity_build_projected_model(length, 1.0, j2, field, states_per_parity, 256, 1e-11)
        model.C_direct = model.C_direct_audit_only
        model.static = dict(spectral_cutoff_even=model.energies[model.n_even - 1], spectral_cutoff_odd=model.energies[-1])
        model.length, model.j2, model.field = (length, j2, field)
        return model
    return _Namespace(**locals())
_unit_pulse_calc = _define_pulse_calc()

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

# Original implementation: sf_3_a_calc.py
def _define_sf_3_a_calc():
    import sys
    sys.dont_write_bytecode = True
    from pathlib import Path
    import numpy as np
    import pandas as pd
    ising = _unit_pulse_calc
    tci = _unit_tci_model_calc
    LENGTHS = range(6, 27, 2)
    ISING_BRANCHES = ((0.0, 1.0, 'Ising'), (0.05, 1.08385, 'Retuned $J_2=0.05$'))
    ISING_STATES = 64
    ISING_CYCLES = 96
    ISING_RAMP = 8
    ISING_AREA = 0.02
    ISING_STEPS = 128
    TCI_G = 0.856
    TCI_STATES = 96
    TCI_CYCLES = 96
    TCI_RAMP = 6
    TCI_AREA = 0.005
    TCI_STEPS = 256
    OUTPUT = Path(__file__).with_name('sf_3_a.csv')
    ISING_COLUMNS = ['tag', 'L', 'J2', 'h', 'n', 'cycles', 'ramp', 'area', 'actual_envelope_area', 'steps', 'quadrature_stride', 'phi1', 'phi2', 'intermediate_detuning', 'output_detuning', 'gamma', 'envelope_scale', 'phase_offset', 'T_measure', 'resolution', 'lambda_value', 'C_direct', 'C_real', 'C_imag', 'error_real', 'error_complex', 'numerator_real', 'numerator_imag', 'denominator_real', 'denominator_imag', 'max_norm_error', 'spectral_cutoff_even', 'spectral_cutoff_odd', 'target_gap']
    TCI_COLUMNS = ['L', 'g', 'n_q0_requested', 'n_even', 'n_odd', 'full_q0', 'measurement_cycles', 'ramp_cycles', 'area', 'steps_per_cycle', 'gap_sigma', 'gap_epsilon', 'gap_ratio', 'M_sigma', 'M_epsilon', 'C_real', 'C_imag', 'C_direct', 'complex_error', 'full_pc_real', 'full_pc_imag', 'calibration_real', 'calibration_imag', 'max_norm_error', 'T_measure', 'T_total', 'lambda_value', 'q0_even_dimension', 'q0_odd_dimension']

    def calculate():
        pieces = []
        for j2, field, series in ISING_BRANCHES:
            rows = []
            for length in LENGTHS:
                model = ising.build_model(length, j2, field, ISING_STATES)
                pulse = ising.forward_pulse(model, cycles=ISING_CYCLES, ramp=ISING_RAMP, area=ISING_AREA, steps=ISING_STEPS)
                C = pulse['estimate']
                duration = (ISING_CYCLES + ISING_RAMP) * 2 * np.pi / model.gap_epsilon
                rows.append(dict(tag='matched_main', L=length, J2=j2, h=field, n=ISING_STATES, cycles=ISING_CYCLES, ramp=ISING_RAMP, area=ISING_AREA, actual_envelope_area=ISING_AREA * (ISING_CYCLES + ISING_RAMP / 2) / (ISING_CYCLES + ISING_RAMP), steps=ISING_STEPS, quadrature_stride=1, phi1=0.0, phi2=0.0, intermediate_detuning=0.0, output_detuning=0.0, gamma=0.0, envelope_scale=1.0, phase_offset=0.0, T_measure=ISING_CYCLES * 2 * np.pi / model.gap_epsilon, resolution=model.gap_epsilon / ISING_CYCLES, lambda_value=ISING_AREA / duration, C_direct=model.C_direct, C_real=C.real, C_imag=C.imag, error_real=C.real - model.C_direct, error_complex=abs(C - model.C_direct), numerator_real=pulse['numerator'].real, numerator_imag=pulse['numerator'].imag, denominator_real=pulse['denominator'].real, denominator_imag=pulse['denominator'].imag, max_norm_error=pulse['max_norm_error'], target_gap=model.gap_epsilon, spectral_cutoff_even=model.static['spectral_cutoff_even'], spectral_cutoff_odd=model.static['spectral_cutoff_odd']))
            frame = pd.DataFrame(rows)[ISING_COLUMNS]
            frame['series'] = series
            pieces.append(frame)
        rows = []
        for length in LENGTHS:
            energy, spin, readout, static = tci.build_model(length, TCI_G, TCI_STATES)
            pulse = tci.finite_pulse(energy, spin, readout, static['gap_sigma'], static['gap_epsilon'], static['M_sigma'], static['M_epsilon'], steps_per_cycle=TCI_STEPS, cycles=TCI_CYCLES, ramp_cycles=TCI_RAMP, area=TCI_AREA)
            C = complex(pulse['C_real'], pulse['C_imag'])
            rows.append(dict(L=length, g=TCI_G, n_q0_requested=TCI_STATES, n_even=static['retained_even'], n_odd=static['retained_odd'], full_q0=static['full_q0'], measurement_cycles=TCI_CYCLES, ramp_cycles=TCI_RAMP, area=TCI_AREA, steps_per_cycle=TCI_STEPS, gap_sigma=static['gap_sigma'], gap_epsilon=static['gap_epsilon'], gap_ratio=static['gap_ratio'], M_sigma=static['M_sigma'], M_epsilon=static['M_epsilon'], C_real=C.real, C_imag=C.imag, C_direct=static['C_direct'], complex_error=abs(C - static['C_direct']), full_pc_real=pulse['S_real'], full_pc_imag=pulse['S_imag'], calibration_real=pulse['K_real'], calibration_imag=pulse['K_imag'], max_norm_error=pulse['max_norm_error'], T_measure=pulse['T_measure'], T_total=pulse['T_total'], lambda_value=pulse['lambda_value'], q0_even_dimension=static['dimension_even'], q0_odd_dimension=static['dimension_odd']))
        frame = pd.DataFrame(rows)[TCI_COLUMNS]
        frame['series'] = 'TCI'
        pieces.append(frame)
        result = pd.concat(pieces, ignore_index=True, sort=False)
        if not np.isfinite(result[['L', 'C_real', 'C_imag', 'C_direct']].to_numpy()).all():
            raise ValueError('Nonfinite pulse coefficient')
        return result
    return _Namespace(**locals())
_unit_sf_3_a_calc = _define_sf_3_a_calc()

def calculate():
 return _unit_sf_3_a_calc.calculate()

OUTPUT=Path(__file__).with_name('sf_4_a.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
