"""Table S2: TFIC gaps, relative vacuum amplitudes, residue and extracted coefficient.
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

# Original implementation: st_2_calc.py
def _define_st_2_calc():
    from pathlib import Path
    import sys
    sys.dont_write_bytecode = True
    import numpy as np
    import pandas as pd
    make_orbits = _unit_st_1_calc.make_orbits
    projected_model = _unit_st_1_calc.projected_model
    OUTPUT = Path(__file__).with_name('st_2.csv')
    LENGTHS = range(6, 27, 2)
    STATES_PER_PARITY = 64
    ETA = 0.005
    DEGREE = 2
    OFFSETS_ETA = (-6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0)

    def laurent_design(delta1, delta_sum, eta=ETA, degree=DEGREE):
        d1 = delta1 + 1j * eta
        ds = delta_sum + 1j * eta
        columns = [1.0 / (d1 * ds)]
        columns += [delta_sum ** q / d1 for q in range(degree + 1)]
        columns += [delta1 ** p / ds for p in range(degree + 1)]
        columns += [delta1 ** p * delta_sum ** (total - p) + 0j for total in range(degree + 1) for p in range(total + 1)]
        return np.column_stack(columns)

    def fit_response(design, response):
        if not np.isfinite(design).all() or not np.isfinite(response).all():
            raise ValueError('Nonfinite Laurent input')
        norms = np.linalg.norm(design, axis=0)
        if np.any(norms == 0) or design.shape[0] < design.shape[1]:
            raise ValueError('Empty or underdetermined Laurent design')
        scaled = design / norms
        coefficients, _, rank, _ = np.linalg.lstsq(scaled, response, rcond=None)
        if rank != design.shape[1]:
            raise ValueError('Rank-deficient Laurent fit')
        return coefficients / norms

    def response_numerators(energies, spin, energy, n_even):
        ne = n_even
        even = energies[:ne]
        odd = energies[ne:]
        numerators = (energy[0, :ne, None] * spin[:ne, ne:] * spin[ne:, 0][None, :], spin[0, ne:, None] * energy[ne:, ne:] * spin[ne:, 0][None, :], spin[0, ne:, None] * energy[ne:, ne:] * spin[ne:, 0][None, :], spin[0, ne:, None] * spin[ne:, :ne] * energy[:ne, 0][None, :])
        return (even, odd, numerators)

    def ordered_response(precomputed, omega_sum, omega_first, eta):
        even, odd, numerator = precomputed
        ec, er = (even[:, None], even[None, :])
        oc, ore = (odd[:, None], odd[None, :])
        transition = omega_sum + oc - ore + 1j * eta
        terms = (np.sum(numerator[0] / ((omega_sum - ec + 1j * eta) * (omega_first - ore + 1j * eta))), -np.sum(numerator[1] / (transition * (omega_first - ore + 1j * eta))), -np.sum(numerator[2] / (transition * (omega_first + oc + 1j * eta))), np.sum(numerator[3] / ((omega_sum + er + 1j * eta) * (omega_first + oc + 1j * eta))))
        return complex(sum(terms))

    def calculate_response(energies, spin, energy, n_even, gap_sigma, gap_epsilon, delta1, delta_sum, eta=ETA):
        precomputed = response_numerators(energies, spin, energy, n_even)
        values = []
        for d1, ds in zip(delta1, delta_sum):
            omega1 = gap_sigma + d1
            omega_sum = gap_epsilon + ds
            omega2 = omega_sum - omega1
            omega_sum = omega1 + omega2
            values.append(ordered_response(precomputed, omega_sum, omega1, eta) + ordered_response(precomputed, omega_sum, omega2, eta))
        return np.asarray(values)

    def fresh_models(lengths=range(6, 27, 2), states_per_parity=64):
        models = {}
        for length in lengths:
            orbits = make_orbits(int(length))
            energy, spin, readout, static = projected_model(int(length), 0.0, 1.0, orbits, np.random.default_rng(2718), states_per_parity=states_per_parity)
            models[int(length)] = dict(energies=energy, O_sigma=spin, O_epsilon=readout, n_even=static['retained_even'], sigma_index=static['retained_even'], epsilon_index=1, M_sigma=static['M_sigma'], M_epsilon=static['M_epsilon'], C_direct=static['C_direct'], metadata=static)
        return models

    def calculate(models=None, lengths=LENGTHS, states_per_parity=STATES_PER_PARITY):
        models = fresh_models(lengths, states_per_parity) if models is None else models
        delta1 = np.repeat(np.asarray(OFFSETS_ETA, dtype=float) * ETA, len(OFFSETS_ETA))
        delta_sum = np.tile(np.asarray(OFFSETS_ETA, dtype=float) * ETA, len(OFFSETS_ETA))
        design = laurent_design(delta1, delta_sum)
        rows = []
        for length, model in sorted(models.items()):
            energies = model['energies']
            si, ei = (model['sigma_index'], model['epsilon_index'])
            response = calculate_response(energies, model['O_sigma'], model['O_epsilon'], model['n_even'], energies[si], energies[ei], delta1, delta_sum)
            coefficients = fit_response(design, response)
            estimate = coefficients[0] / (model['M_epsilon'] * model['M_sigma'] ** 2)
            direct = model['C_direct']
            rows.append({'L': length, 'C_direct': direct, 'C_freq_real': estimate.real, 'C_freq_imag': estimate.imag, 'complex_error': abs(estimate - direct), 'C_from_chi': estimate.real, 'C_from_chi_imag': estimate.imag, 'eta': ETA, 'fit_relative_rms': np.linalg.norm(design @ coefficients - response) / np.linalg.norm(response), 'n_even': model['n_even'], 'n_odd': len(energies) - model['n_even']})
        return pd.DataFrame(rows)
    return _Namespace(**locals())
_unit_st_2_calc = _define_st_2_calc()

# Original implementation: st_35_calc.py
def _define_st_35_calc():
    import sys
    sys.dont_write_bytecode = True
    from pathlib import Path
    import numpy as np
    import pandas as pd
    calculate_response = _unit_st_2_calc.calculate_response
    fit_response = _unit_st_2_calc.fit_response
    fresh_models = _unit_st_2_calc.fresh_models
    laurent_design = _unit_st_2_calc.laurent_design
    LENGTHS = tuple(range(6, 27, 2))
    STATES_PER_PARITY = 64
    ETA = 0.005
    FIT_OFFSETS = np.linspace(-ETA, ETA, 11)
    BACKGROUND_DEGREE = 2
    OUTPUT = Path(__file__).with_name('st_35.csv')

    def calculate(lengths=LENGTHS, states_per_parity=STATES_PER_PARITY):
        models = fresh_models(lengths, states_per_parity)
        first_grid, sum_grid = np.meshgrid(FIT_OFFSETS, FIT_OFFSETS)
        first_offsets, sum_offsets = (first_grid.ravel(), sum_grid.ravel())
        design = laurent_design(first_offsets, sum_offsets, ETA, BACKGROUND_DEGREE)
        frequency_rows = []
        for length, model in sorted(models.items()):
            energies = model['energies']
            response = calculate_response(energies, model['O_sigma'], model['O_epsilon'], model['n_even'], energies[model['sigma_index']], energies[model['epsilon_index']], first_offsets, sum_offsets, ETA)
            coefficients = fit_response(design, response)
            estimate = coefficients[0] / (model['M_epsilon'] * model['M_sigma'] ** 2)
            relative_rms = np.sqrt(np.mean(abs(response - design @ coefficients) ** 2)) / np.sqrt(np.mean(abs(response) ** 2))
            frequency_rows.append(dict(L=length, C_freq_real=estimate.real, C_freq_imag=estimate.imag, fit_relative_rms=relative_rms, eta=ETA))
        frequency = pd.DataFrame(frequency_rows)
        first_length = min(models)
        first = models[first_length]
        first_frequency = frequency.loc[frequency.L == first_length].iloc[0]
        first_residue = (first_frequency.C_freq_real + 1j * first_frequency.C_freq_imag) * first['M_epsilon'] * first['M_sigma'] ** 2
        rows = []
        for length, model in sorted(models.items()):
            fit = frequency.loc[frequency.L == length].iloc[0]
            estimate = fit.C_freq_real + 1j * fit.C_freq_imag
            residue = estimate * model['M_epsilon'] * model['M_sigma'] ** 2
            gap_sigma = model['energies'][model['sigma_index']]
            gap_epsilon = model['energies'][model['epsilon_index']]
            rows.append(dict(L=length, x_sigma_over_cft=2 * length * gap_sigma / np.pi, x_epsilon_over_cft=length * gap_epsilon / (4 * np.pi), M_sigma_relative=model['M_sigma'] / first['M_sigma'], M_epsilon_relative=model['M_epsilon'] / first['M_epsilon'], residue_relative=abs(residue) / abs(first_residue), exact_energy_leg=first_length / length * np.cos(np.pi / (2 * length)) / np.cos(np.pi / (2 * first_length)), C_direct=model['C_direct'], C_from_chi=estimate.real, C_from_chi_imag=estimate.imag, fit_relative_rms=fit.fit_relative_rms, retained_even=model['n_even'], retained_odd=len(model['energies']) - model['n_even'], eta=fit.eta, complex_error=abs(estimate - model['C_direct'])))
        return pd.DataFrame(rows)
    return _Namespace(**locals())
_unit_st_35_calc = _define_st_35_calc()

def calculate():
    return _unit_st_35_calc.calculate()

OUTPUT=Path(__file__).with_name('st_2.csv')
if __name__=='__main__':
    calculate().to_csv(OUTPUT,index=False)
