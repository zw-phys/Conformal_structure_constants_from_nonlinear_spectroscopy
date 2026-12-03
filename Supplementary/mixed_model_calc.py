"""Two-channel mixed pulses. Signal, reference and posterior audit are separate.
The reference accepts exactly two fitted gaps and three vacuum-leg amplitudes.
No excited-state matrix element or target C enters the reference or extraction.
Fourth-order interaction-picture RK4 evolution with channel-generic calibration.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
PHASE_SHIFTS = np.array(((0., 0.), (np.pi, 0.), (0., np.pi), (np.pi, np.pi)))
PHASE_SIGNS = np.array((1., -1., -1., 1.)) / 4
CALIBRATION_KEYS = {"gap_intermediate", "gap_output", "M_first", "M_middle", "M_readout"}


def atomic_npz(path, arrays):
    destination = Path(path).expanduser().resolve()
    if not destination.is_relative_to(HERE) or destination.suffix != ".npz":
        raise ValueError("The output must be a .npz beside this calculation module")
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive = io.BytesIO()
    np.savez_compressed(archive, **arrays)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix="."+destination.name+".",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(archive.getbuffer())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _metadata(model):
    if "metadata" in model:
        return dict(model["metadata"])
    raw = model.get("metadata_json", np.asarray("{}"))
    return json.loads(str(raw.item() if hasattr(raw, "item") else raw))


def _indices(model, metadata, supplied=None):
    aliases = {
        "ground": ("ground", "ground_index", "index_ground", "i0"),
        "sigma": ("sigma", "sigma_index", "index_sigma", "i_sigma"),
        "epsilon": ("epsilon", "eps", "epsilon_index", "eps_index", "index_epsilon", "i_epsilon"),
        "sigma_prime": ("sigma_prime", "sp", "sigma_prime_index", "sp_index", "index_sigma_prime", "i_sigma_prime"),
    }
    containers = [supplied or {}, metadata.get("indices", {}), metadata.get("state_indices", {}),
                  metadata.get("static", {}), metadata, model]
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
    out.setdefault("ground", 0)
    missing = set(aliases)-set(out)
    if missing:
        raise ValueError(f"Missing GLOBAL eigenbasis state indices: {sorted(missing)}")
    if len(set(out.values())) != 4:
        raise ValueError("Ground, sigma, epsilon and sigma-prime must be distinct indices")
    return out


def _complex_json(value):
    value = complex(value)
    return {"real": value.real, "imag": value.imag}


def target_reference_rhs(t, reference, field_a, field_b, calibration):
    """Strict target-only reference; calibration accepts no excited-state link.

    reference[0] is the first-order intermediate amplitude, reference[1] the
    second-order sigma-prime amplitude, both in the interaction picture.
    This function deliberately has no access to model matrices or direct C.
    """
    if set(calibration) != CALIBRATION_KEYS:
        raise ValueError("Reference requires exactly five vacuum-leg calibration inputs")
    ea = calibration["gap_intermediate"]
    ec = calibration["gap_output"]
    derivative = np.empty_like(reference)
    derivative[0] = -1j*calibration["M_first"]*field_a*np.exp(1j*ea*t)
    derivative[1] = -1j*calibration["M_middle"]*field_b*np.exp(1j*(ec-ea)*t)*reference[0]
    return derivative


def extract_mixed_pulse(s_full, s_second, reference):
    """Data-only division; accepts no model, metadata, or excited-state link."""
    reference=np.asarray(reference,complex)
    if np.min(abs(reference))<1e-20:raise FloatingPointError('Target-only reference is too small')
    full=np.asarray(s_full,complex)/reference
    second=np.asarray(s_second,complex)/reference
    return full,second,full-second


def simulate_mixed_model(model, areas=(.005, .02, .1), *, cycles=96., ramp_cycles=6.,
                         steps_per_cycle=256, sample_stride=1, readout="sigma_prime", channel="epsilon_first",
                         output_path=None, indices=None, calibration=None,
                         area_ratio=1., progress=False, model_source=None):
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
    ground, sigma, epsilon, sigma_prime = (idx[k] for k in ("ground", "sigma", "epsilon", "sigma_prime"))
    energy = np.asarray(model.get("energy", model.get("energies")), dtype=float)
    if energy.ndim != 1 or not np.all(np.isfinite(energy)):
        raise ValueError("Finite one-dimensional model energy array required")
    if min(idx.values()) < 0 or max(idx.values()) >= len(energy):
        raise ValueError("State index lies outside the supplied eigenbasis")
    energy = energy-energy[ground]
    if np.min(energy) < -1e-9:
        raise ValueError("Provided ground index is not a ground state")
    if channel not in ("epsilon_first", "sigma_first"):
        raise ValueError("channel must be epsilon_first or sigma_first")
    first_key, middle_key, intermediate, middle_vacuum = (
        ("O_epsilon", "O_sigma", epsilon, sigma) if channel == "epsilon_first"
        else ("O_sigma", "O_epsilon", sigma, epsilon))
    a = np.asarray(model[first_key], dtype=complex)
    b = np.asarray(model[middle_key], dtype=complex)
    qkey = {"sigma_prime":"O_sigma_prime", "O_sigma_prime":"O_sigma_prime",
            "sigma":"O_sigma", "bare":"O_sigma", "O_sigma":"O_sigma"}.get(readout)
    if qkey is None:
        raise ValueError("readout must be sigma_prime or sigma")
    q = np.asarray(model[qkey], dtype=complex)
    for name, operator in (("A", a), ("B", b), ("Q", q)):
        if operator.shape != (len(energy), len(energy)) or not np.all(np.isfinite(operator)):
            raise ValueError(f"Invalid {name} matrix")
        if np.max(abs(operator-operator.conj().T)) > 1e-9:
            raise ValueError(f"{name} must be Hermitian")
    if calibration is None:
        calibration = dict(gap_intermediate=float(energy[intermediate]), gap_output=float(energy[sigma_prime]),
                           M_first=complex(a[intermediate, ground]), M_middle=complex(b[middle_vacuum, ground]),
                           M_readout=complex(q[sigma_prime, ground]))
    else:
        calibration = dict(calibration)
    if set(calibration) != CALIBRATION_KEYS:
        raise ValueError("Supply exactly the five declared calibration entries")
    if not 0 < calibration["gap_intermediate"] < calibration["gap_output"]:
        raise ValueError("Target gaps must obey 0 < intermediate gap < output gap")
    if min(abs(calibration[k]) for k in ("M_first", "M_middle", "M_readout")) < 1e-14:
        raise ValueError("A required vacuum calibration leg vanishes")
    areas = np.asarray(areas, dtype=float)
    if areas.ndim != 1 or len(areas) == 0 or np.any(~np.isfinite(areas)) or np.any(areas <= 0):
        raise ValueError("areas must be finite and positive")
    if cycles <= 0 or ramp_cycles < 0 or steps_per_cycle < 32 or sample_stride < 1 or area_ratio <= 0:
        raise ValueError("Invalid pulse duration, resolution, sampling stride or relative tone area")
    if sample_stride != int(sample_stride):
        raise ValueError("sample_stride must be an integer")
    sample_stride = int(sample_stride)
    omega1 = float(calibration["gap_intermediate"])
    omega_lock = float(calibration["gap_output"])
    omega2 = omega_lock-omega1
    period = 2*np.pi/omega_lock
    nr = int(round(ramp_cycles*steps_per_cycle))
    ns = int(round((ramp_cycles+cycles)*steps_per_cycle))
    if not np.isclose(nr, ramp_cycles*steps_per_cycle) or not np.isclose(ns,(ramp_cycles+cycles)*steps_per_cycle):
        raise ValueError("Cycle counts must yield integer integration steps")
    tr, tm, total = ramp_cycles*period, cycles*period, (ramp_cycles+cycles)*period
    times = np.linspace(0., total, ns+1)
    dt = total/ns
    saved_indices = np.unique(np.r_[np.arange(nr, ns+1, sample_stride), ns]).astype(int)
    slots = np.full(ns+1, -1, dtype=int)
    slots[saved_indices] = np.arange(len(saved_indices))
    batch = len(areas)*4
    dimension = len(energy)
    # Column groups are the full state, Dyson psi[1], Dyson psi[2].
    state = np.zeros((dimension, 3*batch), dtype=complex)
    state[ground, :batch] = 1.
    reference = np.zeros((2, batch), dtype=complex)
    phase1, phase2 = (np.tile(PHASE_SHIFTS[:, k], len(areas)) for k in (0, 1))
    amplitude_a = np.repeat(areas/total, 4)
    amplitude_b = amplitude_a*area_ratio
    names = ("full_traces", "second_traces", "reference_traces", "dyson_02_traces", "dyson_11_traces")
    traces = {name:np.empty((len(areas),4,len(saved_indices))) for name in names}
    locks = {name:np.zeros((len(areas),4), dtype=complex) for name in names}
    max_norm_error = 0.
    max_dyson_norm2_error = 0.

    def rhs(t, psi, ref):
        envelope = 1. if tr == 0 or t >= tr else np.sin(np.pi*t/(2*tr))**2
        fa = amplitude_a*envelope*np.cos(omega1*t+phase1)
        fb = amplitude_b*envelope*np.cos(omega2*t+phase2)
        rotate = np.exp(-1j*energy*t)
        rotated = rotate[:,None]*psi[:, :2*batch]
        applied = (a @ rotated)*np.r_[fa,fa] + (b @ rotated)*np.r_[fb,fb]
        applied *= -1j*rotate.conj()[:,None]
        derivative = np.empty_like(psi)
        derivative[:, :batch] = applied[:, :batch]
        derivative[:, batch:2*batch] = -1j*rotate.conj()[:,None]*(a[:,ground,None]*fa+b[:,ground,None]*fb)
        derivative[:, 2*batch:] = applied[:, batch:]
        return derivative, target_reference_rhs(t, ref, fa, fb, calibration)

    for step,t in enumerate(times):
        if step >= nr:
            physical = np.exp(-1j*energy*t)[:,None]*state
            full, first, second = (physical[:,j*batch:(j+1)*batch] for j in range(3))
            full_obs = np.einsum("ij,ij->j", full.conj(), q@full).real
            second_02 = 2*np.real(q[ground]@second)
            second_11 = np.einsum("ij,ij->j", first.conj(), q@first).real
            reference_obs = 2*np.real(np.conj(calibration["M_readout"])*np.exp(-1j*omega_lock*t)*reference[1])
            observations = (full_obs, second_02+second_11, reference_obs, second_02, second_11)
            weight = .5 if step in (nr,ns) else 1.
            multiplier = 2*dt/tm*weight*np.exp(-1j*omega_lock*t)
            for name,values in zip(names,observations):
                shaped = values.reshape(len(areas),4)
                locks[name] += multiplier*shaped
                if slots[step] >= 0:
                    traces[name][:,:,slots[step]] = shaped
        if step == ns:
            break
        k1,r1 = rhs(t,state,reference)
        k2,r2 = rhs(t+dt/2,state+dt*k1/2,reference+dt*r1/2)
        k3,r3 = rhs(t+dt/2,state+dt*k2/2,reference+dt*r2/2)
        k4,r4 = rhs(t+dt,state+dt*k3,reference+dt*r3)
        state += dt*(k1+2*k2+2*k3+k4)/6
        reference += dt*(r1+2*r2+2*r3+r4)/6
        norm = np.sum(abs(state[:,:batch])**2,axis=0)
        if not np.all(np.isfinite(norm)):
            raise FloatingPointError("Nonfinite full-state norm")
        max_norm_error = max(max_norm_error,float(np.max(abs(norm-1))))
        dyson_norm2 = 2*state[ground,2*batch:].real + np.sum(abs(state[:,batch:2*batch])**2,axis=0)
        max_dyson_norm2_error = max(max_dyson_norm2_error,float(np.max(abs(dyson_norm2))))
        if progress and (step+1)%max(1,ns//8)==0:
            print(f"mixed {step+1}/{ns} D={dimension} elapsed={time.perf_counter()-started:.2f}s",flush=True)
    signals = {name:values@PHASE_SIGNS for name,values in locks.items()}
    k = signals["reference_traces"]
    if np.min(abs(k)) < 1e-20:
        raise FloatingPointError("Target-only reference is too small for a stable ratio")
    cfull,csecond,higher = extract_mixed_pulse(signals["full_traces"],signals["second_traces"],k)
    report = dict(schema_version="1.0", source=model_source, source_metadata=metadata, indices=idx,
                  readout=qkey, channel=channel, dimension=dimension, cycles=float(cycles), ramp_cycles=float(ramp_cycles),
                  steps_per_cycle=int(steps_per_cycle), sample_stride=sample_stride, area_ratio=float(area_ratio),
                  dt=dt, T_ramp=tr, T_measure=tm, T_total=total, omega1=omega1,omega2=omega2,omega_lock=omega_lock,
                  calibration={key:(_complex_json(value) if key.startswith("M_") else float(value))
                               for key,value in calibration.items()},
                  reference_path=f"ONLY 0 --{first_key}--> {channel.removesuffix('_first')} --unit-link {middle_key}--> sigma_prime",
                  reference_readout="ONLY 0 <-> sigma_prime, with vacuum M_readout",
                  reverse_order="Present in full and complete Dyson second order, absent from target reference",
                  signal_convention="s=S4/4; four drive signs=(+,-,-,+)/4",
                  max_full_norm_error=max_norm_error, max_Dyson_order2_norm_identity_error=max_dyson_norm2_error,
                  maximum_energy_phase_step=float(np.ptp(energy)*dt),
                  samples_per_fastest_retained_period=float(2*np.pi/(np.ptp(energy)*dt)) if np.ptp(energy)>0 else None,
                  elapsed_seconds=time.perf_counter()-started,
                  norm_policy="Full state is not renormalized; norm conservation is an independent diagnostic",
                  audit_direct_use="Not read by this integrator, reference or extractor; caller may audit after return")
    result = dict(areas=areas, times=times[saved_indices], saved_step_indices=saved_indices,
                  phase_shifts=PHASE_SHIFTS,phase_signs=PHASE_SIGNS,
                  s_full=signals["full_traces"],s_second=signals["second_traces"],K=k,
                  C_full=cfull,C_second=csecond,higher=higher,
                  higher_real=higher.real,higher_imag=higher.imag,
                  s_second_02=signals["dyson_02_traces"],s_second_11=signals["dyson_11_traces"],
                  full_locks=locks["full_traces"],second_locks=locks["second_traces"],reference_locks=locks["reference_traces"],
                  metadata_json=np.asarray(json.dumps(report,ensure_ascii=False)),**traces)
    if output_path is not None:
        atomic_npz(output_path,result)
    return result


def simulate_mixed(model_path, areas=(.005,.02,.1), **kwargs):
    path = Path(model_path).expanduser().resolve()
    with np.load(path,allow_pickle=False) as archive:
        model = {key:archive[key] for key in archive.files}
    return simulate_mixed_model(model,areas,model_source=str(path),**kwargs)



def _inputs(E, A, B, C, eta):
    E = np.asarray(E, dtype=float)
    if E.ndim != 1 or len(E) < 2 or not np.all(np.isfinite(E)):
        raise ValueError("E must be a finite 1D energy array with vacuum at index zero")
    E = E - E[0]
    if np.min(E) < -1e-10:
        raise ValueError("Index zero must be a ground state")
    operators = [np.asarray(operator, dtype=complex) for operator in (A, B, C)]
    if any(operator.shape != (len(E), len(E)) or not np.all(np.isfinite(operator))
           for operator in operators):
        raise ValueError("Every operator must be a finite square matrix matching E")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive and finite")
    return E, *operators

def _numerators(A, B, C):
    return (
        C[0, :, None] * B * A[None, :, 0],
        -B[0, :, None] * C * A[None, :, 0],
        -A[0, :, None] * C * B[None, :, 0],
        A[0, :, None] * B * C[None, :, 0],
    )

def ordered_response(E, A, B, C, Omega, w, eta):
    """All four Lehmann terms of chi_{C;BA}(Omega,w), scalar or broadcast grid.

    The terms are CBA - BCA - ACB + ABC, with their distinct denominators.
    This function never identifies or retains only a target matrix element.
    """
    E, A, B, C = _inputs(E, A, B, C, eta)
    omegas, ws = np.broadcast_arrays(np.asarray(Omega, dtype=float), np.asarray(w, dtype=float))
    numerators = _numerators(A, B, C)
    em, en = E[:, None], E[None, :]
    result = np.empty(omegas.size, dtype=complex)
    for index, (output, first) in enumerate(zip(omegas.flat, ws.flat)):
        transition = output + em - en + 1j * eta
        result[index] = (
            np.sum(numerators[0] / ((output - em + 1j * eta) * (first - en + 1j * eta)))
            + np.sum(numerators[1] / (transition * (first - en + 1j * eta)))
            + np.sum(numerators[2] / (transition * (first + em + 1j * eta)))
            + np.sum(numerators[3] / ((output + en + 1j * eta) * (first + em + 1j * eta)))
        )
    result = result.reshape(omegas.shape)
    return complex(result) if result.ndim == 0 else result

def full_response(E, A, B, C, Omega, w, eta):
    """Both tone orders for A at w and B at Omega-w, including four paths each."""
    return (ordered_response(E, A, B, C, Omega, w, eta)
            + ordered_response(E, B, A, C, Omega, np.asarray(Omega) - np.asarray(w), eta))

def response_grid(E, A, B, C, gap_first, gap_output, eta, *, halfwidth=None, points=9):
    """Construct a full response grid. Full matrices are confined to this stage."""
    if halfwidth is None:
        halfwidth = 4 * eta
    if halfwidth <= 0 or points < 3 or int(points) != points:
        raise ValueError("Use positive halfwidth and at least three points per axis")
    offsets = np.linspace(-halfwidth, halfwidth, int(points))
    d1, ds = np.meshgrid(offsets, offsets, indexing="ij")
    w = gap_first + d1
    output = gap_output + ds
    values = full_response(E, A, B, C, output, w, eta)
    return {"delta_first": d1, "delta_output": ds, "omega_first": w,
            "omega_output": output, "response": values, "eta": float(eta),
            "gap_first": float(gap_first), "gap_output": float(gap_output),
            "halfwidth": float(halfwidth), "points": int(points)}

def canonical_laurent_design(delta_first, delta_output, eta, degree=4):
    """Canonical nonredundant two-variable Laurent basis, with physical units."""
    if degree < 0 or int(degree) != degree or eta <= 0:
        raise ValueError("degree must be nonnegative integer and eta positive")
    d1, ds = np.broadcast_arrays(np.asarray(delta_first, float), np.asarray(delta_output, float))
    d1, ds = d1.ravel(), ds.ravel()
    D1, Ds = d1 + 1j * eta, ds + 1j * eta
    columns, labels = [1 / (D1 * Ds)], ["double_pole_residue"]
    for q in range(degree + 1):
        columns.append(ds**q / D1)
        labels.append(f"output_offset^{q}/D_first")
    for p in range(degree + 1):
        columns.append(d1**p / Ds)
        labels.append(f"first_offset^{p}/D_output")
    for total in range(degree + 1):
        for p in range(total + 1):
            columns.append(d1**p * ds**(total-p))
            labels.append(f"first_offset^{p}*output_offset^{total-p}")
    return np.column_stack(columns), labels

def canonical_laurent_fit(delta_first, delta_output, response, eta, *, degree=4,
                          ground_normalization=1.0):
    """Data-only extraction: response samples, frequency offsets and ground inputs.

    This interface accepts neither Hamiltonian matrices nor a target/direct OPE
    value. ground_normalization = M_readout * M_probe * M_first, all measured
    from vacuum-to-target transitions. It is not fitted to the nonlinear data.
    """
    normalization = float(ground_normalization)
    if not np.isfinite(normalization) or normalization == 0:
        raise ValueError("ground_normalization must be finite and nonzero; its measured sign is retained")
    design, labels = canonical_laurent_design(delta_first, delta_output, eta, degree)
    values = np.asarray(response, complex).ravel()
    if len(values) != len(design) or not np.all(np.isfinite(values)):
        raise ValueError("response must contain one finite value per grid point")
    if len(values) < design.shape[1]:
        raise ValueError("Insufficient samples for the requested canonical degree")
    norms = np.linalg.norm(design, axis=0)
    scaled = design / norms
    scaled_coefficients, _, rank, singular_values = np.linalg.lstsq(scaled, values, rcond=None)
    coefficients = scaled_coefficients / norms
    predicted = design @ coefficients
    residual = values - predicted
    residue = complex(coefficients[0])
    # The row explicitly maps independent response-sample noise to residue error.
    residue_weights = np.linalg.pinv(scaled)[0] / norms[0]
    response_norm = np.linalg.norm(values)
    return {"residue": residue, "C_extracted": residue / normalization,
            "degree": int(degree), "samples": int(len(values)), "columns": int(design.shape[1]),
            "rank": int(rank), "full_rank": bool(rank == design.shape[1]),
            "condition_number_scaled": float(singular_values[0] / singular_values[-1]),
            "smallest_singular_value_scaled": float(singular_values[-1]),
            "absolute_rms_residual": float(np.sqrt(np.mean(abs(residual)**2))),
            "relative_rms_residual": float(np.linalg.norm(residual) / response_norm) if response_norm else 0.,
            "residue_noise_variance_factor": float(np.sum(abs(residue_weights)**2)),
            "ground_normalization": normalization, "coefficients": coefficients,
            "coefficient_labels": labels, "fitted_response": predicted.reshape(np.shape(response)),
            "residual": residual.reshape(np.shape(response)), "residue_weights": residue_weights}

def build_mixed_model(length, g=.856, states=96):
    """Build projected matrices and vacuum-calibrated Qprime; no target C input."""
    from tci_model_calc import build_model
    energy,z,q,static,bridge=build_model(length,g=g,states=states,auxiliary='XZ')
    ne=static['retained_even'];no=static['retained_odd']
    aux=np.zeros_like(z);aux[:ne,ne:]=bridge;aux[ne:,:ne]=bridge.conj().T
    sigma=ne+int(static['sigma_index_odd']);epsilon=int(static['epsilon_index_even']);prime=ne+1
    beta=float(np.real(aux[sigma,0]/z[sigma,0]));qp=beta*z-aux
    phases=np.ones(len(energy))
    for i,link in [(sigma,z[sigma,0]),(epsilon,q[epsilon,0]),(prime,qp[prime,0])]:
        if abs(link.imag)>1e-9 or abs(link.real)<1e-12:raise ValueError('Non-real or zero calibration leg')
        phases[i]=np.sign(link.real)
    for op in [z,q,qp,aux]:op*=phases[:,None]*phases[None,:]
    meta=dict(L=length,g=g,retained_even=ne,retained_odd=no,indices=dict(ground=0,sigma=sigma,epsilon=epsilon,sigma_prime=prime),beta=beta)
    return dict(energy=energy,O_sigma=z,O_epsilon=q,O_sigma_prime=qp,O_aux=aux,metadata=meta)

def mixed_frequency_from_model(model,calibration,channel,eta,points=9,degree=4):
    """Generate complete response, then pass only its samples and linear inputs to fit."""
    a,b=('O_epsilon','O_sigma') if channel=='epsilon_first' else ('O_sigma','O_epsilon')
    grid=response_grid(model['energy'],model[a],model[b],model['O_sigma_prime'],calibration['gap_intermediate'],calibration['gap_output'],eta,points=points)
    normalization=float(np.real(np.conj(calibration['M_readout'])*calibration['M_middle']*calibration['M_first']))
    fit=canonical_laurent_fit(grid['delta_first'],grid['delta_output'],grid['response'],eta,degree=degree,ground_normalization=normalization)
    return grid,fit
