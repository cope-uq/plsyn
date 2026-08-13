from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from baseline import _require_module, fit_pca_kde, sample_scores, tqdm_iter

try:
    import numpy as np
except ImportError:
    np = None

try:
    from numba import njit
except ImportError:
    def njit(*args: Any, **kwargs: Any) -> Any:
        def decorator(func: Any) -> Any:
            return func
        return decorator


DEFAULT_QUENCH_INITIAL_GUESS = [0.5, 5, 0.5, 100, 0.005] #[0.432, 7.51, 0.475, 150, 0.00439] #[38.3, 0.146, 0.0034, 4400, 0.0035] #
DEFAULT_QUENCH_BOUNDS = [
    (0.1, 100.0),
    (0.01, 10.0),
    (1e-6, 1.0),
    (1.0, 10000.0),
    (1e-3, 1e-2),
]


@dataclass
class QuenchModelObject:
    parameter_matrix: Any
    components: Any | None
    explained_variance: Any | None
    scores: Any | None
    trace_length: int
    trace_count: int
    pca_components: int | None
    thickness_fit: float
    density_fit: float
    molecular_weight_fit: float
    site_density_fit: float
    intro_duration_fit: float
    nx_fit: int
    nt_fit: int
    a_mean: float
    initial_guess: Any
    bounds: Any


QuenchModelArtifact = QuenchModelObject


def compute_site_density(density: float, molecular_weight: float) -> float:
    if density <= 0:
        raise SystemExit("--density must be positive.")
    if molecular_weight <= 0:
        raise SystemExit("--molecular-weight must be positive.")
    return float(density * 6.022e23 / molecular_weight * 1e-21)


@njit(cache=True)
def build_analyte_profile_numba(
    time_axis: Any,
    amplitude: float,
    intro_time: float,
    intro_duration: float,
) -> Any:
    profile = np.zeros_like(time_axis, dtype=np.float64)
    intro_end = intro_time + intro_duration
    for index in range(time_axis.shape[0]):
        if intro_time <= time_axis[index] < intro_end:
            profile[index] = amplitude
    return profile


@njit(cache=True)
def film_concentration_numba(
    nt: int,
    nx: int,
    dt: float,
    dx: float,
    diffusion: float,
    kf: float,
    kb: float,
    site_density: float,
    analyte_profile: Any,
) -> tuple[Any, Any]:
    q = np.zeros((nt, nx), dtype=np.float64)
    qs = np.zeros((nt, nx), dtype=np.float64)

    for time_index in range(nt - 1):
        q[time_index + 1, 0] = analyte_profile[time_index]
        for position_index in range(1, nx - 1):
            delta_kf = (
                kf
                * q[time_index, position_index]
                * (site_density - qs[time_index, position_index])
                * dt
            )
            delta_kb = kb * qs[time_index, position_index] * dt
            diffusion_term = (
                diffusion
                * dt
                * (
                    q[time_index, position_index - 1]
                    - 2.0 * q[time_index, position_index]
                    + q[time_index, position_index + 1]
                )
                / (dx * dx)
            )
            q[time_index + 1, position_index] = (
                q[time_index, position_index] + diffusion_term - delta_kf + delta_kb
            )
            qs[time_index + 1, position_index] = (
                qs[time_index, position_index] + delta_kf - delta_kb
            )
        q[time_index + 1, nx - 1] = q[time_index + 1, nx - 2]

    return q, qs


@njit(cache=True)
def calc_pl_intensity_numba(concentration_matrix: Any, kq: float, thickness: float) -> Any:
    nx = concentration_matrix.shape[1]
    dx = thickness / (nx - 1)
    intensity = np.zeros(concentration_matrix.shape[0], dtype=np.float64)

    for index in range(concentration_matrix.shape[0]):
        conc_profile = concentration_matrix[index]
        total = 0.5 / (1.0 + kq * conc_profile[0])
        for inner_index in range(1, nx - 1):
            total += 1.0 / (1.0 + kq * conc_profile[inner_index])
        total += 0.5 / (1.0 + kq * conc_profile[nx - 1])
        intensity[index] = dx * total

    max_intensity = np.max(intensity)
    if max_intensity > 0.0:
        intensity = intensity / max_intensity
    return intensity


@njit(cache=True)
def simulate_quench_response_numba(
    time_axis: Any,
    params: Any,
    site_density: float,
    thickness: float,
    intro_time: float,
    intro_duration: float,
    nx: int,
    nt: int,
) -> Any:
    diffusion, kf, kb, kq, amplitude = params
    sim_time = np.linspace(float(time_axis[0]), float(time_axis[-1]), nt)
    dt = float(sim_time[1] - sim_time[0])
    dx = float(thickness / (nx - 1))
    analyte_profile = build_analyte_profile_numba(
        sim_time,
        amplitude=amplitude,
        intro_time=intro_time,
        intro_duration=intro_duration,
    )
    q, qs = film_concentration_numba(
        nt=nt,
        nx=nx,
        dt=dt,
        dx=dx,
        diffusion=diffusion,
        kf=kf,
        kb=kb,
        site_density=site_density,
        analyte_profile=analyte_profile,
    )
    intensity_full = calc_pl_intensity_numba(q + qs, kq=kq, thickness=thickness)
    step = max(1, int(len(intensity_full) / len(time_axis)))
    return intensity_full[::step][: len(time_axis)]


def simulate_quench_response(
    time_axis: Any,
    params: Any,
    site_density: float,
    thickness: float,
    intro_time: float,
    intro_duration: float,
    nx: int,
    nt: int,
) -> Any:
    if nx < 3:
        raise SystemExit("--nx must be at least 3.")
    if nt < 10:
        raise SystemExit("--nt must be at least 10.")
    if thickness <= 0:
        raise SystemExit("--film-thickness must be positive.")

    return simulate_quench_response_numba(
        np.asarray(time_axis, dtype=float),
        np.asarray(params, dtype=float),
        float(site_density),
        float(thickness),
        float(intro_time),
        float(intro_duration),
        int(nx),
        int(nt),
    )


@njit(cache=True)
def quench_objective_numba(
    params: Any,
    time_axis: Any,
    normalized_trace: Any,
    site_density: float,
    thickness: float,
    intro_time: float,
    intro_duration: float,
    nx: int,
    nt: int,
) -> float:
    simulated = simulate_quench_response_numba(
        time_axis=time_axis,
        params=params,
        site_density=site_density,
        thickness=thickness,
        intro_time=intro_time,
        intro_duration=intro_duration,
        nx=nx,
        nt=nt,
    )
    if simulated.shape[0] != normalized_trace.shape[0]:
        return 1e12

    loss = 0.0
    for index in range(simulated.shape[0]):
        value = simulated[index]
        if np.isnan(value) or np.isinf(value):
            return 1e12
        residual = normalized_trace[index] - value
        loss += residual * residual
    return loss


def fit_single_quench_trace(
    time_axis: Any,
    trace: Any,
    site_density: float,
    thickness: float,
    intro_time: float,
    intro_duration: float,
    nx: int,
    nt: int,
    initial_guess: Any,
    bounds: Any,
) -> Any:
    np = _require_module("numpy")
    scipy_optimize = _require_module("scipy.optimize")

    normalized = np.asarray(trace, dtype=float) / float(trace[0])

    def objective(params: Any) -> float:
        return quench_objective_numba(
            np.asarray(params, dtype=float),
            time_axis=time_axis,
            normalized_trace=normalized,
            site_density=site_density,
            thickness=thickness,
            intro_time=intro_time,
            intro_duration=intro_duration,
            nx=nx,
            nt=nt,
        )

    result = scipy_optimize.minimize(
        objective,
        x0=np.asarray(initial_guess, dtype=float),
        method="Nelder-Mead",
        bounds=bounds,
        options={"maxiter": 10000},
    )
    if not result.success:
        print(f"Quench fit warning: {result.message}", file=sys.stderr)
    return np.asarray(result.x, dtype=float)


def fit_quench_parameters(
    dataset: Any,
    density: float,
    molecular_weight: float,
    thickness: float,
    intro_time: float,
    intro_duration: float,
    nx: int,
    nt: int,
    max_traces: int | None,
    seed: int | None,
    initial_guess: Any,
    bounds: Any,
) -> QuenchModelObject:
    np = _require_module("numpy")

    site_density = compute_site_density(density, molecular_weight)
    initial_guess = np.asarray(initial_guess, dtype=float)
    bounds_array = np.asarray(bounds, dtype=float)

    trace_indices = np.arange(dataset.trace_count)
    if max_traces is not None and max_traces < dataset.trace_count:
        rng = np.random.default_rng(seed)
        trace_indices = np.sort(rng.choice(trace_indices, size=max_traces, replace=False))

    fitted_params = []
    for index in tqdm_iter(trace_indices, len(trace_indices), "Quench fit"):
        fitted = fit_single_quench_trace(
            time_axis=dataset.time,
            trace=dataset.traces[index],
            site_density=site_density,
            thickness=thickness,
            intro_time=intro_time,
            intro_duration=intro_duration,
            nx=nx,
            nt=nt,
            initial_guess=initial_guess,
            bounds=[tuple(pair) for pair in bounds_array],
        )
        fitted_params.append(fitted)

    parameter_matrix = np.asarray(fitted_params, dtype=float)
    return QuenchModelObject(
        parameter_matrix=parameter_matrix,
        components=None,
        explained_variance=None,
        scores=None,
        trace_length=dataset.trace_length,
        trace_count=int(parameter_matrix.shape[0]),
        pca_components=None,
        thickness_fit=float(thickness),
        density_fit=float(density),
        molecular_weight_fit=float(molecular_weight),
        site_density_fit=float(site_density),
        intro_duration_fit=float(intro_duration),
        nx_fit=int(nx),
        nt_fit=int(nt),
        a_mean=float(np.mean(parameter_matrix[:, 4])),
        initial_guess=initial_guess,
        bounds=bounds_array,
    )


def fit_quench_kde(model: QuenchModelObject, pca_components: int) -> QuenchModelObject:
    parameter_matrix = _require_module("numpy").asarray(model.parameter_matrix, dtype=float)
    components, scores, explained_variance, fitted_pca_components = fit_pca_kde(
        parameter_matrix[:, :4],
        requested_components=pca_components,
        label="Quench model",
    )

    return QuenchModelObject(
        parameter_matrix=parameter_matrix,
        components=components,
        explained_variance=explained_variance,
        scores=scores,
        trace_length=model.trace_length,
        trace_count=model.trace_count,
        pca_components=fitted_pca_components,
        thickness_fit=model.thickness_fit,
        density_fit=model.density_fit,
        molecular_weight_fit=model.molecular_weight_fit,
        site_density_fit=model.site_density_fit,
        intro_duration_fit=model.intro_duration_fit,
        nx_fit=model.nx_fit,
        nt_fit=model.nt_fit,
        a_mean=model.a_mean,
        initial_guess=model.initial_guess,
        bounds=model.bounds,
    )


def sample_quench_traces(
    quench_model: QuenchModelObject | None,
    n: int,
    length: int,
    dt: float,
    seed: int | None,
    concentration: float,
    density: float | None,
    molecular_weight: float | None,
    thickness: float | None,
    intro_time: float | None,
    intro_duration: float | None,
    nx: int | None,
    nt: int | None,
) -> tuple[Any, Any]:
    np = _require_module("numpy")
    if quench_model is None:
        raise SystemExit("Sensor object does not contain a quench model.")
    if quench_model.components is None or quench_model.scores is None:
        raise SystemExit("Sensor object does not contain a fitted quench KDE.")

    density = quench_model.density_fit if density is None else density
    molecular_weight = (
        quench_model.molecular_weight_fit if molecular_weight is None else molecular_weight
    )
    thickness = quench_model.thickness_fit if thickness is None else thickness
    intro_time = 0.0 if intro_time is None else intro_time
    intro_duration = quench_model.intro_duration_fit if intro_duration is None else intro_duration
    nx = quench_model.nx_fit if nx is None else nx
    nt = quench_model.nt_fit if nt is None else nt

    time_axis = np.arange(length, dtype=float) * dt
    site_density = compute_site_density(density, molecular_weight)
    sampled_scores = sample_scores(quench_model.scores, max(n * 4, n), seed)

    traces = []
    for sampled in sampled_scores:
        params = sampled @ quench_model.components
        if np.any(params <= 0):
            continue
        full_params = np.asarray(
            [params[0], params[1], params[2], params[3], concentration * quench_model.a_mean],
            dtype=float,
        )
        trace = simulate_quench_response(
            time_axis,
            full_params,
            site_density,
            thickness,
            intro_time,
            intro_duration,
            nx,
            nt,
        )
        if np.all(np.isfinite(trace)) and np.all(trace > 0):
            traces.append(trace)
        if len(traces) == n:
            break

    if len(traces) < n:
        raise SystemExit("Could not generate enough valid quench traces.")
    return time_axis, np.asarray(traces, dtype=float)
