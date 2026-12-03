"""Supplementary Fig. S1(c): Original broadening/window/background-degree scan; optional diagnostics are not separate outputs.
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

# Original implementation: sf_4_a_calc.py
def _define_sf_4_a_calc():
    from pathlib import Path
    import argparse
    import sys
    sys.dont_write_bytecode = True
    import numpy as np
    import pandas as pd
    HERE = Path(__file__).resolve().parent
    OUTPUT = HERE / 'sf_4_a.csv'
    LENGTH = 14
    N_EVEN = N_ODD = 24
    ETA = 0.005
    BACKGROUND_DEGREE = 2
    GRID_POINTS = 100
    COORDINATES = np.linspace(-6.0, 6.0, GRID_POINTS)
    FIT_POINTS_PER_AXIS = 11
    DEFAULT_FIT_OFFSETS = np.array([-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6], dtype=float)

    def projected_operators(length=LENGTH, states=N_EVEN):
        build_ising_model = _unit_pulse_calc.build_ising_model
        model = build_ising_model(length, 1.0, 1.0, states, 256, 1e-12)
        if (model.sigma_index_odd, model.epsilon_index_even) != (0, 1):
            raise ValueError('Unexpected Ising target branches')
        ne = model.n_low_even
        return (model.energies[:ne], model.energies[ne:], model.O_sigma, model.O_epsilon_connected)

    def projected_model(length=LENGTH, states=N_EVEN):
        e, o, s, z = projected_operators(length, states)
        ne = len(e)
        if not 0 < o[0] < e[1] or not np.isfinite(s).all() or (not np.isfinite(z).all()):
            raise ValueError('Invalid fresh Ising spectrum or projected probes')
        for matrix in (s, z):
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        numerators = (z[0, :ne, None] * s[:ne, ne:] * s[ne:, 0][None, :], s[0, ne:, None] * z[ne:, ne:] * s[ne:, 0][None, :], s[0, ne:, None] * z[ne:, ne:] * s[ne:, 0][None, :], s[0, ne:, None] * s[ne:, :ne] * z[:ne, 0][None, :])
        return (e, o, numerators, s, z)

    def ordered_response(model, omega_sum, omega_first, eta):
        e, o, n = model[:3]
        transition = omega_sum + o[:, None] - o[None, :] + 1j * eta
        t1 = np.sum(n[0] / ((omega_sum - e[:, None] + 1j * eta) * (omega_first - o[None, :] + 1j * eta)))
        t2 = -np.sum(n[1] / (transition * (omega_first - o[None, :] + 1j * eta)))
        t3 = -np.sum(n[2] / (transition * (omega_first + o[:, None] + 1j * eta)))
        t4 = np.sum(n[3] / ((omega_sum + e[None, :] + 1j * eta) * (omega_first + o[:, None] + 1j * eta)))
        return complex(t1 + t2 + t3 + t4)

    def response(model, delta1, delta_sum, eta):
        first = model[1][0] + delta1
        second = model[0][1] + delta_sum - first
        total = first + second
        return ordered_response(model, total, first, eta) + ordered_response(model, total, second, eta)

    def laurent_row(delta1, delta_sum, eta, degree):
        d1, ds = (delta1 + 1j * eta, delta_sum + 1j * eta)
        row = [1.0 / (d1 * ds)]
        row.extend((delta_sum ** q / d1 for q in range(degree + 1)))
        row.extend((delta1 ** p / ds for p in range(degree + 1)))
        row.extend((delta1 ** p * delta_sum ** (total - p) + 0j for total in range(degree + 1) for p in range(total + 1)))
        return row

    def fit_laurent(model, eta=ETA, width=6, degree=BACKGROUND_DEGREE, offsets=None):
        if offsets is None:
            offsets = np.linspace(-width, width, FIT_POINTS_PER_AXIS)
        design, values = ([], [])
        for x in offsets:
            for y in offsets:
                d1, ds = (float(x) * eta, float(y) * eta)
                design.append(laurent_row(d1, ds, eta, degree))
                values.append(response(model, d1, ds, eta))
        design, values = (np.asarray(design), np.asarray(values))
        if not np.isfinite(design).all() or not np.isfinite(values).all():
            raise ValueError('Nonfinite fit input')
        norms = np.linalg.norm(design, axis=0)
        if design.shape[0] < design.shape[1] or np.any(norms == 0):
            raise ValueError('Underdetermined design or zero column')
        scaled = design / norms
        coeff, _, rank, singular = np.linalg.lstsq(scaled, values, rcond=None)
        if rank != design.shape[1]:
            raise ValueError('Rank-deficient Laurent fit')
        coeff = coeff / norms
        residual = values - design @ coeff
        rms = float(np.sqrt(np.mean(abs(residual) ** 2)))
        metadata = dict(singular_min_scaled=singular[-1], singular_max_scaled=singular[0], rank=rank, n_rows=len(values), n_columns=design.shape[1], rms_abs=rms, relative_rms=rms / np.sqrt(np.mean(abs(values) ** 2)), condition_number_scaled=singular[0] / singular[-1])
        return (coeff, metadata)

    def calculate_grid():
        model = projected_model()
        coefficients, meta = fit_laurent(model, offsets=DEFAULT_FIT_OFFSETS)
        full = np.empty((GRID_POINTS, GRID_POINTS), dtype=complex)
        fitted = np.empty_like(full)
        for i, x in enumerate(COORDINATES):
            for j, y in enumerate(COORDINATES):
                d1, ds = (x * ETA, y * ETA)
                full[i, j] = response(model, d1, ds, ETA)
                fitted[i, j] = np.asarray(laurent_row(d1, ds, ETA, BACKGROUND_DEGREE)) @ coefficients
        residual = full - fitted
        if not np.isfinite(residual).all():
            raise ValueError('Nonfinite frequency-grid residual')
        i, j = np.indices(residual.shape)
        ds, d1 = np.meshgrid(COORDINATES, COORDINATES)
        result = pd.DataFrame(dict(image_row=i.ravel(), image_column=j.ravel(), delta1_eta=d1.ravel(), deltaSigma_eta=ds.ravel(), response=full.real.ravel(), fit=fitted.real.ravel(), residual=residual.real.ravel(), response_imag=full.imag.ravel(), fit_imag=fitted.imag.ravel(), residual_imag=residual.imag.ravel()))
        for key, value in dict(L=LENGTH, eta=ETA, background_degree=BACKGROUND_DEGREE, n_even=N_EVEN, n_odd=N_ODD, fit_points=meta['n_rows'], fit_rank=meta['rank']).items():
            result[key] = value
        return result

    def calculate_scan():
        model = projected_model()
        direct = model[3][1, len(model[0])] / model[3][len(model[0]), 0]
        normalization = model[4][1, 0] * model[3][len(model[0]), 0] ** 2
        rows = []
        for degree in (1, 2, 3):
            configuration = 0
            for eta in (0.0025, 0.005, 0.01):
                for width in (3, 6, 9):
                    coeff, meta = fit_laurent(model, eta, width, degree)
                    estimate = coeff[0] / normalization
                    error = abs(estimate - direct)
                    rows.append(dict(L=LENGTH, eta=eta, width_eta=width, degree=degree, C_real=estimate.real, C_imag=estimate.imag, complex_audit_error=error, **meta, configuration_index=configuration, complex_error_recomputed=error, C_direct_for_recheck=direct))
                    configuration += 1
        return pd.DataFrame(rows)
    return _Namespace(**locals())
_unit_sf_4_a_calc = _define_sf_4_a_calc()

# Original implementation: sf_4_c_calc.py
def _define_sf_4_c_calc():
    from pathlib import Path
    import argparse
    import sys
    sys.dont_write_bytecode = True
    import numpy as np
    import pandas as pd
    HERE = Path(__file__).resolve().parent
    OUTPUT = HERE / 'sf_4_c.csv'
    LENGTH = 14
    N_EVEN = N_ODD = 24
    ETA = 0.005
    BACKGROUND_DEGREE = 2
    GRID_POINTS = 100
    COORDINATES = np.linspace(-6.0, 6.0, GRID_POINTS)
    FIT_POINTS_PER_AXIS = 11
    DEFAULT_FIT_OFFSETS = np.array([-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6], dtype=float)
    projected_operators = _unit_sf_4_a_calc.projected_operators

    def projected_model(length=LENGTH, states=N_EVEN):
        e, o, s, z = projected_operators(length, states)
        ne = len(e)
        if not 0 < o[0] < e[1] or not np.isfinite(s).all() or (not np.isfinite(z).all()):
            raise ValueError('Invalid fresh Ising spectrum or projected probes')
        for matrix in (s, z):
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        numerators = (z[0, :ne, None] * s[:ne, ne:] * s[ne:, 0][None, :], s[0, ne:, None] * z[ne:, ne:] * s[ne:, 0][None, :], s[0, ne:, None] * z[ne:, ne:] * s[ne:, 0][None, :], s[0, ne:, None] * s[ne:, :ne] * z[:ne, 0][None, :])
        return (e, o, numerators, s, z)

    def ordered_response(model, omega_sum, omega_first, eta):
        e, o, n = model[:3]
        transition = omega_sum + o[:, None] - o[None, :] + 1j * eta
        t1 = np.sum(n[0] / ((omega_sum - e[:, None] + 1j * eta) * (omega_first - o[None, :] + 1j * eta)))
        t2 = -np.sum(n[1] / (transition * (omega_first - o[None, :] + 1j * eta)))
        t3 = -np.sum(n[2] / (transition * (omega_first + o[:, None] + 1j * eta)))
        t4 = np.sum(n[3] / ((omega_sum + e[None, :] + 1j * eta) * (omega_first + o[:, None] + 1j * eta)))
        return complex(t1 + t2 + t3 + t4)

    def response(model, delta1, delta_sum, eta):
        first = model[1][0] + delta1
        second = model[0][1] + delta_sum - first
        total = first + second
        return ordered_response(model, total, first, eta) + ordered_response(model, total, second, eta)

    def laurent_row(delta1, delta_sum, eta, degree):
        d1, ds = (delta1 + 1j * eta, delta_sum + 1j * eta)
        row = [1.0 / (d1 * ds)]
        row.extend((delta_sum ** q / d1 for q in range(degree + 1)))
        row.extend((delta1 ** p / ds for p in range(degree + 1)))
        row.extend((delta1 ** p * delta_sum ** (total - p) + 0j for total in range(degree + 1) for p in range(total + 1)))
        return row

    def validate_design(design, values=None):
        raw = np.asarray(design)
        if raw.ndim != 2:
            raise ValueError(f'design must be a matrix, got shape {raw.shape}')
        if raw.shape[0] == 0 or raw.shape[1] == 0:
            raise np.linalg.LinAlgError(f'empty design {raw.shape}')
        if raw.shape[0] < raw.shape[1]:
            raise np.linalg.LinAlgError(f'underdetermined design: {raw.shape[0]} rows, {raw.shape[1]} columns')
        dtype = np.result_type(raw.dtype, np.float64)
        if values is not None:
            dtype = np.result_type(dtype, np.asarray(values).dtype)
        A = np.asarray(raw, dtype=dtype)
        if not np.all(np.isfinite(A)):
            raise ValueError('design contains nonfinite values')
        y = None
        if values is not None:
            y = np.asarray(values, dtype=dtype)
            if y.ndim != 1 or y.shape[0] != A.shape[0]:
                raise ValueError(f'values shape {y.shape} does not match {A.shape[0]} design rows')
            if not np.all(np.isfinite(y)):
                raise ValueError('values contain nonfinite values')
        norms = np.linalg.norm(A, axis=0)
        if not np.all(np.isfinite(norms)):
            raise ValueError('nonfinite design column norms')
        if np.any(norms == 0):
            raise np.linalg.LinAlgError('design contains a zero column')
        scaled = A / norms[None, :]
        sv = np.linalg.svd(scaled, compute_uv=False)
        tolerance = np.finfo(sv.dtype).eps * max(A.shape) * sv[0]
        rank = int(np.sum(sv > tolerance))
        if rank != A.shape[1]:
            raise np.linalg.LinAlgError(f'rank-deficient design: rank {rank}, columns {A.shape[1]} (duplicate/dependent columns)')
        return (A, y, norms, scaled, sv)

    def solve_lstsq(design, values):
        A, y, norms, scaled, sv = validate_design(design, values)
        bscaled, _, rank, sv_solve = np.linalg.lstsq(scaled, y, rcond=None)
        if rank != A.shape[1]:
            raise np.linalg.LinAlgError(f'least-squares solver returned rank {rank} for {A.shape[1]} columns')
        coefficients = bscaled / norms
        if not np.all(np.isfinite(coefficients)):
            raise FloatingPointError('fit produced nonfinite coefficients')
        residual = y - A @ coefficients
        rss = float(np.sum(abs(residual) ** 2))
        rms = float(np.sqrt(rss / len(y)))
        yrms = float(np.sqrt(np.mean(abs(y) ** 2)))
        meta = dict(n_rows=int(A.shape[0]), n_columns=int(A.shape[1]), rank=int(rank), singular_min_scaled=float(sv_solve[-1]), singular_max_scaled=float(sv_solve[0]), condition_number_scaled=float(sv_solve[0] / sv_solve[-1]), rms_abs=rms, relative_rms=rms / yrms if yrms else 0.0, residual_sum_squares=rss)
        return (coefficients, meta)

    def fit_laurent(model, eta=ETA, width=6, degree=BACKGROUND_DEGREE, offsets=None):
        if offsets is None:
            offsets = np.linspace(-width, width, FIT_POINTS_PER_AXIS)
        design, values = ([], [])
        for x in offsets:
            for y in offsets:
                d1, ds = (float(x) * eta, float(y) * eta)
                design.append(laurent_row(d1, ds, eta, degree))
                values.append(response(model, d1, ds, eta))
        design, values = (np.asarray(design), np.asarray(values))
        coeff, metadata = solve_lstsq(design, values)
        metadata.pop('residual_sum_squares')
        return (coeff, metadata)

    def calculate_grid():
        model = projected_model()
        coefficients, meta = fit_laurent(model, offsets=DEFAULT_FIT_OFFSETS)
        full = np.empty((GRID_POINTS, GRID_POINTS), dtype=complex)
        fitted = np.empty_like(full)
        for i, x in enumerate(COORDINATES):
            for j, y in enumerate(COORDINATES):
                d1, ds = (x * ETA, y * ETA)
                full[i, j] = response(model, d1, ds, ETA)
                fitted[i, j] = np.asarray(laurent_row(d1, ds, ETA, BACKGROUND_DEGREE)) @ coefficients
        residual = full - fitted
        if not np.isfinite(residual).all():
            raise ValueError('Nonfinite frequency-grid residual')
        i, j = np.indices(residual.shape)
        ds, d1 = np.meshgrid(COORDINATES, COORDINATES)
        result = pd.DataFrame(dict(image_row=i.ravel(), image_column=j.ravel(), delta1_eta=d1.ravel(), deltaSigma_eta=ds.ravel(), response=full.real.ravel(), fit=fitted.real.ravel(), residual=residual.real.ravel(), response_imag=full.imag.ravel(), fit_imag=fitted.imag.ravel(), residual_imag=residual.imag.ravel()))
        for key, value in dict(L=LENGTH, eta=ETA, background_degree=BACKGROUND_DEGREE, n_even=N_EVEN, n_odd=N_ODD, fit_points=meta['n_rows'], fit_rank=meta['rank']).items():
            result[key] = value
        return result

    def calculate_scan():
        model = projected_model()
        direct = model[3][1, len(model[0])] / model[3][len(model[0]), 0]
        normalization = model[4][1, 0] * model[3][len(model[0]), 0] ** 2
        rows = []
        for degree in (1, 2, 3):
            configuration = 0
            for eta in (0.0025, 0.005, 0.01):
                for width in (3, 6, 9):
                    coeff, meta = fit_laurent(model, eta, width, degree)
                    estimate = coeff[0] / normalization
                    error = abs(estimate - direct)
                    rows.append(dict(L=LENGTH, eta=eta, width_eta=width, degree=degree, C_real=estimate.real, C_imag=estimate.imag, complex_audit_error=error, **meta, configuration_index=configuration, complex_error_recomputed=error, C_direct_for_recheck=direct))
                    configuration += 1
        return pd.DataFrame(rows)

    def numerical_diagnostics():
        model = projected_model()
        design = np.array([laurent_row(x * ETA, y * ETA, ETA, 2) for x in DEFAULT_FIT_OFFSETS for y in DEFAULT_FIT_OFFSETS])
        clean = np.array([response(model, x * ETA, y * ETA, ETA) for x in DEFAULT_FIT_OFFSETS for y in DEFAULT_FIT_OFFSETS])
        duplicate = design.copy()
        duplicate[:, 1] = duplicate[:, 0]
        zero = design.copy()
        zero[:, 1] = 0
        nonfinite = clean.copy()
        nonfinite[0] = np.nan
        invalid = ((design[:9], clean[:9]), (duplicate, clean), (zero, clean), (design, nonfinite), (design, clean[:-1]))
        rejected = 0
        for matrix, values in invalid:
            try:
                solve_lstsq(matrix, values)
            except (ValueError, np.linalg.LinAlgError):
                rejected += 1
            else:
                raise AssertionError('Production fit accepted invalid input')
        rng = np.random.default_rng(20274710)
        scale = 0.0001 * np.sqrt(np.mean(abs(clean) ** 2))
        normalization = model[4][1, 0] * model[3][len(model[0]), 0] ** 2
        estimates = []
        for _ in range(200):
            noise = scale * (rng.normal(size=clean.shape) + 1j * rng.normal(size=clean.shape)) / np.sqrt(2)
            coefficients, _ = solve_lstsq(design, clean + noise)
            estimates.append(coefficients[0] / normalization)
        estimates = np.asarray(estimates)
        diagnostics = dict(rejected_fit_cases=rejected, noise_seed=20274710, noise_draws=200, noise_mean_real=np.mean(estimates.real), noise_std_real=np.std(estimates.real, ddof=1), noise_q025_real=np.quantile(estimates.real, 0.025), noise_q975_real=np.quantile(estimates.real, 0.975), noise_imag_rms=np.sqrt(np.mean(estimates.imag ** 2)))
        diagnostics.update(independent_liouville_check())
        return diagnostics

    def independent_liouville_check():
        from scipy.linalg import solve_sylvester
        length, dim = (4, 16)
        hamiltonian = np.zeros((dim, dim))
        spin, energy = (np.zeros_like(hamiltonian), np.zeros_like(hamiltonian))
        for state in range(dim):
            z = [1 - 2 * (state >> site & 1) for site in range(length)]
            zz = sum((z[site] * z[(site + 1) % length] for site in range(length)))
            hamiltonian[state, state] = -zz
            spin[state, state] = sum(z) / length
            energy[state, state] = zz / length
            for site in range(length):
                target = state ^ 1 << site
                hamiltonian[target, state] = -1
                energy[target, state] = -1 / length
        energies, vectors = np.linalg.eigh(hamiltonian)
        energies -= energies[0]
        a = vectors.T @ spin @ vectors
        c = vectors.T @ energy @ vectors
        c -= c[0, 0] * np.eye(dim)
        sigma_index = int(np.argmax(abs(a[1:, 0]))) + 1
        epsilon_index = int(np.argmax(abs(c[1:, 0]))) + 1
        rng = np.random.default_rng(20261016)
        q = np.linalg.qr(rng.normal(size=(dim, dim)))[0]
        h, ar, cr = (q @ np.diag(energies) @ q.T, q @ a @ q.T, q @ c @ q.T)
        rho, identity = (np.outer(q[:, 0], q[:, 0]), np.eye(dim))
        e_col, e_row = (energies[:, None], energies[None, :])
        n1 = c[0, :, None] * a * a[:, 0][None, :]
        n2 = a[0, :, None] * c * a[:, 0][None, :]
        n4 = a[0, :, None] * a * c[:, 0][None, :]

        def spectral(total, first):
            transition = total + e_col - e_row + 1j * ETA
            return np.sum(n1 / ((total - e_col + 1j * ETA) * (first - e_row + 1j * ETA))) - np.sum(n2 / (transition * (first - e_row + 1j * ETA))) - np.sum(n2 / (transition * (first + e_col + 1j * ETA))) + np.sum(n4 / ((total + e_row + 1j * ETA) * (first + e_col + 1j * ETA)))

        def liouville(total, first):
            r1 = solve_sylvester((first + 1j * ETA) * identity - h, h, ar @ rho - rho @ ar)
            r2 = solve_sylvester((total + 1j * ETA) * identity - h, h, ar @ r1 - r1 @ ar)
            return np.trace(cr @ r2)
        spectral_values, independent_values = ([], [])
        for x in DEFAULT_FIT_OFFSETS:
            for y in DEFAULT_FIT_OFFSETS:
                first = energies[sigma_index] + x * ETA
                total = energies[epsilon_index] + y * ETA
                spectral_values.append(spectral(total, first) + spectral(total, total - first))
                independent_values.append(liouville(total, first) + liouville(total, total - first))
        spectral_values, independent_values = (np.array(spectral_values), np.array(independent_values))
        error = np.linalg.norm(spectral_values - independent_values) / np.linalg.norm(spectral_values)
        if error > 1e-10:
            raise AssertionError(f'Independent Liouville validation failed: {error}')
        return dict(liouville_length=length, liouville_relative_error=error)
    return _Namespace(**locals())
_unit_sf_4_c_calc = _define_sf_4_c_calc()

def calculate():
 return _unit_sf_4_c_calc.calculate_scan()

OUTPUT=Path(__file__).with_name('sf_1_c.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
