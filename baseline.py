from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_NOISE_WINDOW_SIZE = 60
DEFAULT_WAVELET = "db4"
DEFAULT_WAVELET_LEVEL = 5
DEFAULT_BASELINE_FIT_TRIALS = 100
DEFAULT_KDE_BANDWIDTH = "scott"


def _require_module(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise SystemExit(
            f"Missing required dependency '{name}'. Install before running this command."
        ) from exc


def tqdm_iter(iterable: Any, total: int, desc: str) -> Any:
    return _require_module("tqdm.auto").tqdm(iterable, total=total, desc=desc)


@dataclass
class TraceDataset:
    time: Any
    traces: Any

    @property
    def trace_count(self) -> int:
        return int(self.traces.shape[0])

    @property
    def trace_length(self) -> int:
        return int(self.traces.shape[1])


@dataclass
class NoiseModelObject:
    params: Any
    fit_points: int
    baseline_trace_length: int
    baseline_trace_count: int


@dataclass
class BaselineModelObject:
    components: Any
    explained_variance: Any
    scores: Any
    pc_params: Any
    trace_length: int
    trace_count: int
    pca_components: int
    exp_components: int


NoiseModelArtifact = NoiseModelObject
BaselineModelArtifact = BaselineModelObject


def load_trace_csv(path: str | Path) -> TraceDataset:
    np = _require_module("numpy")
    pd = _require_module("pandas")

    csv_path = Path(path)
    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise SystemExit(
            f"{csv_path} must contain at least one time column and one trace column."
        )

    time = df.iloc[:, 0].to_numpy(dtype=float)
    traces = df.iloc[:, 1:].to_numpy(dtype=float).T

    if traces.ndim != 2:
        raise SystemExit(f"{csv_path} produced an invalid trace matrix.")
    if traces.shape[1] != time.shape[0]:
        raise SystemExit(f"{csv_path} has mismatched time and trace lengths after loading.")
    if traces.shape[0] == 0:
        raise SystemExit(f"{csv_path} does not contain any trace columns.")
    if np.isnan(time).any() or np.isnan(traces).any():
        raise SystemExit(f"{csv_path} contains NaN values.")

    deltas = np.diff(time)
    if np.any(deltas <= 0):
        raise SystemExit(
            f"{csv_path} must have a strictly increasing time axis in the first column."
        )

    return TraceDataset(time=time, traces=traces)


def wavelet_denoise(
    trace: Any,
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_WAVELET_LEVEL,
) -> tuple[Any, Any]:
    np = _require_module("numpy")
    pywt = _require_module("pywt")

    signal = np.asarray(trace, dtype=float)
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2.0 * np.log(signal.size))

    for index in range(1, len(coeffs)):
        coeffs[index] = pywt.threshold(coeffs[index], threshold, mode="soft")

    denoised = pywt.waverec(coeffs, wavelet)
    if denoised.shape[0] > signal.shape[0]:
        denoised = denoised[: signal.shape[0]]

    return denoised, signal - denoised


def collect_noise_windows(traces: Any) -> tuple[Any, Any, Any]:
    np = _require_module("numpy")

    if traces.shape[1] <= DEFAULT_NOISE_WINDOW_SIZE:
        raise SystemExit(
            "Trace length must be greater than the fixed noise window size."
        )

    pls = []
    stds = []
    denoised_traces = []

    for trace in tqdm_iter(traces, total=traces.shape[0], desc="Noise fit"):
        denoised, noise = wavelet_denoise(trace)
        for end in range(DEFAULT_NOISE_WINDOW_SIZE, noise.shape[0] + 1):
            start = end - DEFAULT_NOISE_WINDOW_SIZE
            pls.append(float(np.mean(denoised[start:end])))
            stds.append(float(np.std(noise[start:end], ddof=1)))
        denoised_traces.append(denoised)

    return (
        np.asarray(pls, dtype=float),
        np.asarray(stds, dtype=float),
        np.asarray(denoised_traces, dtype=float),
    )


def fit_noise_model(dataset: TraceDataset) -> tuple[NoiseModelObject, Any]:
    np = _require_module("numpy")
    scipy_optimize = _require_module("scipy.optimize")

    pls, stds, denoised_traces = collect_noise_windows(dataset.traces)

    def linear_model(x: Any, a: float, b: float) -> Any:
        return a * x + b

    params, _ = scipy_optimize.curve_fit(linear_model, pls, stds)
    model = NoiseModelObject(
        params=np.asarray(params, dtype=float),
        fit_points=int(pls.shape[0]),
        baseline_trace_length=dataset.trace_length,
        baseline_trace_count=dataset.trace_count,
    )
    return model, denoised_traces


def sum_exp(x: Any, params: Any) -> Any:
    np = _require_module("numpy")

    y_pred = np.zeros_like(x, dtype=float)
    for index in range(0, len(params), 2):
        y_pred += params[index] * np.exp(params[index + 1] * x)
    return y_pred


def fit_exponential_parameters(
    x_data: Any,
    y_data: Any,
    n_components: int,
    rng: Any,
) -> tuple[Any, float]:
    np = _require_module("numpy")
    scipy_optimize = _require_module("scipy.optimize")

    if n_components < 1:
        raise SystemExit("--exp-components must be at least 1.")

    def objective(params: Any) -> float:
        residual = y_data - sum_exp(x_data, params)
        return float(np.sum(residual**2))

    bounds = []
    for _ in range(n_components):
        bounds.extend([(None, None), (None, 0.0)])

    best_params = None
    best_loss = float("inf")
    for _ in range(DEFAULT_BASELINE_FIT_TRIALS):
        initial = []
        for _ in range(n_components):
            initial.append(float(rng.uniform(-0.1, 0.1)))
            initial.append(float(rng.uniform(-0.1, 0.0)))
        result = scipy_optimize.minimize(
            objective,
            x0=np.asarray(initial, dtype=float),
            method="L-BFGS-B",
            bounds=bounds,
        )
        if result.success and result.fun < best_loss:
            best_params = np.asarray(result.x, dtype=float)
            best_loss = float(result.fun)

    if best_params is None:
        raise SystemExit("Failed to fit exponential parameters for the baseline PCs.")

    return best_params, best_loss


def custom_pca(x: Any, n_components: int) -> tuple[Any, Any, Any]:
    np = _require_module("numpy")

    if n_components < 1:
        raise SystemExit("--pca-components must be at least 1.")
    if n_components > x.shape[0]:
        raise SystemExit(
            "--pca-components cannot exceed the number of traces in the baseline CSV."
        )

    covariance = (x.T @ x) / (x.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    components = eigenvectors[:, :n_components].T
    explained_variance = eigenvalues[:n_components] / np.sum(eigenvalues)
    scores = x @ components.T
    return components, scores, explained_variance


def fit_pca_kde(x: Any, requested_components: int, label: str) -> tuple[Any, Any, Any, int]:
    np = _require_module("numpy")
    scipy_stats = _require_module("scipy.stats")

    max_components = min(requested_components, x.shape[0] - 1, x.shape[1])
    if max_components < 1:
        raise SystemExit(f"{label} needs at least two fitted samples for KDE fitting.")

    for component_count in range(max_components, 0, -1):
        components, scores, explained_variance = custom_pca(x, component_count)
        if np.any(np.std(scores, axis=0) <= 1e-12):
            continue
        try:
            scipy_stats.gaussian_kde(scores.T, bw_method=DEFAULT_KDE_BANDWIDTH)
            return components, scores, explained_variance, component_count
        except Exception:
            continue

    raise SystemExit(
        f"{label} could not build a stable KDE from the fitted data. "
        "The fitted samples likely collapse to too few unique values."
    )


def fit_baseline_model(
    dataset: TraceDataset,
    pca_components: int,
    exp_components: int,
    seed: int | None,
) -> BaselineModelObject:
    np = _require_module("numpy")

    denoised_matrix = np.asarray(
        [wavelet_denoise(trace)[0] for trace in tqdm_iter(dataset.traces, dataset.trace_count, "Baseline denoise")],
        dtype=float,
    )
    components, scores, explained_variance, fitted_pca_components = fit_pca_kde(
        denoised_matrix,
        requested_components=pca_components,
        label="Baseline model",
    )

    rng = np.random.default_rng(seed)
    x_axis = np.arange(dataset.trace_length, dtype=float)
    pc_params = []
    for component in tqdm_iter(components, components.shape[0], "Baseline PCs"):
        params, _ = fit_exponential_parameters(x_axis, component, exp_components, rng)
        pc_params.append(params)

    return BaselineModelObject(
        components=components,
        explained_variance=explained_variance,
        scores=scores,
        pc_params=np.asarray(pc_params, dtype=float),
        trace_length=dataset.trace_length,
        trace_count=dataset.trace_count,
        pca_components=fitted_pca_components,
        exp_components=exp_components,
    )


def build_kde(samples: Any) -> Any:
    return _require_module("scipy.stats").gaussian_kde(
        samples.T,
        bw_method=DEFAULT_KDE_BANDWIDTH,
    )


def sample_scores(scores: Any, n: int, seed: int | None) -> Any:
    np = _require_module("numpy")
    if seed is not None:
        np.random.seed(seed)
    return build_kde(scores).resample(size=n).T


def sample_baseline_traces(
    baseline_model: BaselineModelObject | None,
    noise_model: NoiseModelObject | None,
    n: int,
    length: int,
    seed: int | None,
    with_noise: bool,
) -> Any:
    np = _require_module("numpy")
    if baseline_model is None:
        raise SystemExit("Sensor object does not contain a baseline model.")

    sampled_scores = sample_scores(baseline_model.scores, max(n * 4, n), seed)
    x_axis = np.arange(length, dtype=float)
    pc_curves = np.asarray(
        [sum_exp(x_axis, params) for params in baseline_model.pc_params],
        dtype=float,
    )

    traces = []
    for sampled in sampled_scores:
        trace = sampled @ pc_curves
        if np.all(trace > 0):
            traces.append(trace)
        if len(traces) == n:
            break

    if len(traces) < n:
        raise SystemExit("Could not generate enough positive baseline traces.")

    traces = np.asarray(traces, dtype=float)
    if with_noise and noise_model is not None:
        a, b = noise_model.params
        if seed is not None:
            np.random.seed(seed)
        traces = traces + np.random.normal(0.0, traces * a + b, traces.shape)
    return traces
