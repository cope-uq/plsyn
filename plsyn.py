from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from baseline import (
    BaselineModelObject,
    NoiseModelObject,
    _require_module,
    fit_baseline_model,
    fit_noise_model,
    load_trace_csv,
    sample_baseline_traces,
)
from quench import (
    DEFAULT_QUENCH_BOUNDS,
    DEFAULT_QUENCH_INITIAL_GUESS,
    QuenchModelObject,
    fit_quench_kde,
    fit_quench_parameters,
    sample_quench_traces,
)
from plots import plot_dataset, plot_kde, plot_trace_array


OUTPUT_DIR = Path("data/out")


@dataclass
class SensorObject:
    noise: NoiseModelObject | None = None
    baseline: BaselineModelObject | None = None
    quench: QuenchModelObject | None = None


SensorArtifact = SensorObject


def parse_float_list(text: str, expected_length: int, option_name: str) -> list[float]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) != expected_length:
        raise SystemExit(
            f"{option_name} must contain exactly {expected_length} comma-separated values."
        )
    try:
        return [float(part) for part in parts]
    except ValueError as exc:
        raise SystemExit(f"{option_name} must contain only numeric values.") from exc


def parse_bounds(text: str, expected_length: int) -> list[tuple[float, float]]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) != expected_length:
        raise SystemExit(
            f"--bounds must contain exactly {expected_length} low:high pairs."
        )

    bounds = []
    for part in parts:
        if ":" not in part:
            raise SystemExit("--bounds must use low:high pairs separated by commas.")
        lower_text, upper_text = [value.strip() for value in part.split(":", 1)]
        try:
            lower = float(lower_text)
            upper = float(upper_text)
        except ValueError as exc:
            raise SystemExit("--bounds must contain only numeric low:high pairs.") from exc
        if lower >= upper:
            raise SystemExit("Each --bounds pair must satisfy low < high.")
        bounds.append((lower, upper))
    return bounds


def resolve_output_path(path: str | Path) -> Path:
    output_path = Path(path)
    if output_path.parts[: len(OUTPUT_DIR.parts)] != OUTPUT_DIR.parts:
        output_path = OUTPUT_DIR / (
            Path(output_path.name) if output_path.is_absolute() else output_path
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def load_or_create_sensor(path: str | Path) -> SensorObject:
    sensor_path = resolve_output_path(path)
    return load_sensor_object(sensor_path) if sensor_path.exists() else SensorObject()


def save_and_print_sensor(path: str | Path, sensor: SensorObject) -> int:
    save_sensor_object(path, sensor)
    print_sensor_summary(sensor)
    return 0


def save_sensor_object(path: str | Path, sensor: SensorObject) -> None:
    np = _require_module("numpy")

    arrays: dict[str, Any] = {}
    metadata: dict[str, Any] = {}

    if sensor.noise is not None:
        metadata["noise"] = {
            "fit_points": sensor.noise.fit_points,
            "baseline_trace_length": sensor.noise.baseline_trace_length,
            "baseline_trace_count": sensor.noise.baseline_trace_count,
        }
        arrays["noise_params"] = sensor.noise.params

    if sensor.baseline is not None:
        metadata["baseline"] = {
            "trace_length": sensor.baseline.trace_length,
            "trace_count": sensor.baseline.trace_count,
            "pca_components": sensor.baseline.pca_components,
            "exp_components": sensor.baseline.exp_components,
        }
        arrays["baseline_components"] = sensor.baseline.components
        arrays["baseline_explained_variance"] = sensor.baseline.explained_variance
        arrays["baseline_scores"] = sensor.baseline.scores
        arrays["baseline_pc_params"] = sensor.baseline.pc_params

    if sensor.quench is not None:
        metadata["quench"] = {
            "trace_length": sensor.quench.trace_length,
            "trace_count": sensor.quench.trace_count,
            "pca_components": sensor.quench.pca_components,
            "thickness_fit": sensor.quench.thickness_fit,
            "density_fit": sensor.quench.density_fit,
            "molecular_weight_fit": sensor.quench.molecular_weight_fit,
            "site_density_fit": sensor.quench.site_density_fit,
            "intro_duration_fit": sensor.quench.intro_duration_fit,
            "nx_fit": sensor.quench.nx_fit,
            "nt_fit": sensor.quench.nt_fit,
            "a_mean": sensor.quench.a_mean,
        }
        arrays["quench_parameter_matrix"] = sensor.quench.parameter_matrix
        arrays["quench_initial_guess"] = sensor.quench.initial_guess
        arrays["quench_bounds"] = sensor.quench.bounds
        if sensor.quench.components is not None:
            arrays["quench_components"] = sensor.quench.components
        if sensor.quench.explained_variance is not None:
            arrays["quench_explained_variance"] = sensor.quench.explained_variance
        if sensor.quench.scores is not None:
            arrays["quench_scores"] = sensor.quench.scores

    arrays["metadata_json"] = np.asarray(json.dumps(metadata), dtype=np.str_)
    np.savez_compressed(resolve_output_path(path), **arrays)


def load_sensor_object(path: str | Path) -> SensorObject:
    np = _require_module("numpy")

    sensor_path = resolve_output_path(path)
    if not sensor_path.exists():
        raise SystemExit(f"Sensor object not found: {sensor_path}")

    with np.load(sensor_path, allow_pickle=False) as data:
        if "metadata_json" not in data:
            raise SystemExit(f"{sensor_path} is not a valid sensor object.")

        metadata = json.loads(str(data["metadata_json"].item()))
        sensor = SensorObject()

        if "noise_params" in data:
            noise_meta = metadata.get("noise", {})
            sensor.noise = NoiseModelObject(
                params=data["noise_params"],
                fit_points=int(noise_meta.get("fit_points", 0)),
                baseline_trace_length=int(noise_meta.get("baseline_trace_length", 0)),
                baseline_trace_count=int(noise_meta.get("baseline_trace_count", 0)),
            )

        if "baseline_components" in data:
            baseline_meta = metadata.get("baseline", {})
            components = data["baseline_components"]
            scores = data["baseline_scores"]
            pc_params = data["baseline_pc_params"]
            sensor.baseline = BaselineModelObject(
                components=components,
                explained_variance=data["baseline_explained_variance"],
                scores=scores,
                pc_params=pc_params,
                trace_length=int(baseline_meta.get("trace_length", components.shape[1])),
                trace_count=int(baseline_meta.get("trace_count", scores.shape[0])),
                pca_components=int(
                    baseline_meta.get("pca_components", components.shape[0])
                ),
                exp_components=int(
                    baseline_meta.get("exp_components", pc_params.shape[1] // 2)
                ),
            )

        if "quench_parameter_matrix" in data:
            quench_meta = metadata.get("quench", {})
            parameter_matrix = data["quench_parameter_matrix"]
            sensor.quench = QuenchModelObject(
                parameter_matrix=parameter_matrix,
                components=data["quench_components"] if "quench_components" in data else None,
                explained_variance=(
                    data["quench_explained_variance"]
                    if "quench_explained_variance" in data
                    else None
                ),
                scores=data["quench_scores"] if "quench_scores" in data else None,
                trace_length=int(quench_meta.get("trace_length", parameter_matrix.shape[1])),
                trace_count=int(quench_meta.get("trace_count", parameter_matrix.shape[0])),
                pca_components=(
                    int(quench_meta["pca_components"])
                    if quench_meta.get("pca_components") is not None
                    else None
                ),
                thickness_fit=float(quench_meta.get("thickness_fit", 0.0)),
                density_fit=float(quench_meta.get("density_fit", 0.0)),
                molecular_weight_fit=float(quench_meta.get("molecular_weight_fit", 0.0)),
                site_density_fit=float(quench_meta.get("site_density_fit", 0.0)),
                intro_duration_fit=float(quench_meta.get("intro_duration_fit", 0.0)),
                nx_fit=int(quench_meta.get("nx_fit", 0)),
                nt_fit=int(quench_meta.get("nt_fit", 0)),
                a_mean=float(quench_meta.get("a_mean", parameter_matrix[:, 4].mean())),
                initial_guess=data["quench_initial_guess"],
                bounds=data["quench_bounds"],
            )

    return sensor


def print_sensor_summary(sensor: SensorObject) -> None:
    payload: dict[str, Any] = {}

    if sensor.noise is not None:
        payload["noise"] = {
            "params": [float(value) for value in sensor.noise.params],
            "fit_points": sensor.noise.fit_points,
            "baseline_trace_length": sensor.noise.baseline_trace_length,
            "baseline_trace_count": sensor.noise.baseline_trace_count,
        }

    if sensor.baseline is not None:
        payload["baseline"] = {
            "trace_length": sensor.baseline.trace_length,
            "trace_count": sensor.baseline.trace_count,
            "pca_components": sensor.baseline.pca_components,
            "exp_components": sensor.baseline.exp_components,
            "explained_variance": [
                float(value) for value in sensor.baseline.explained_variance
            ],
        }

    if sensor.quench is not None:
        payload["quench"] = {
            "trace_length": sensor.quench.trace_length,
            "trace_count": sensor.quench.trace_count,
            "pca_components": sensor.quench.pca_components,
            "a_mean": sensor.quench.a_mean,
            "thickness_fit": sensor.quench.thickness_fit,
            "density_fit": sensor.quench.density_fit,
            "molecular_weight_fit": sensor.quench.molecular_weight_fit,
            "site_density_fit": sensor.quench.site_density_fit,
            "intro_duration_fit": sensor.quench.intro_duration_fit,
            "nx_fit": sensor.quench.nx_fit,
            "nt_fit": sensor.quench.nt_fit,
        }
        if sensor.quench.explained_variance is not None:
            payload["quench"]["explained_variance"] = [
                float(value) for value in sensor.quench.explained_variance
            ]

    print(json.dumps(payload, indent=2, sort_keys=True))


load_sensor_artifact = load_sensor_object
save_sensor_artifact = save_sensor_object


def sample_full_traces(
    sensor: SensorObject,
    n: int,
    length: int,
    quench_length: int,
    quench_dt: float,
    seed: int | None,
    concentration: float,
    density: float | None,
    molecular_weight: float | None,
    thickness: float | None,
    intro_time: float | None,
    intro_duration: float | None,
    nx: int | None,
    nt: int | None,
    quench_start_index: int | None,
    no_noise: bool,
) -> tuple[Any, Any]:
    np = _require_module("numpy")

    baselines = sample_baseline_traces(
        sensor.baseline,
        sensor.noise,
        n=n,
        length=length,
        seed=seed,
        with_noise=False,
    )
    _, quenches = sample_quench_traces(
        sensor.quench,
        n=n,
        length=quench_length,
        dt=quench_dt,
        seed=seed,
        concentration=concentration,
        density=density,
        molecular_weight=molecular_weight,
        thickness=thickness,
        intro_time=intro_time,
        intro_duration=intro_duration,
        nx=nx,
        nt=nt,
    )

    start = length - quench_length if quench_start_index is None else quench_start_index
    end = start + quench_length
    if start < 0 or end > length:
        raise SystemExit("Quench segment does not fit inside the baseline length.")

    combined = baselines.copy()
    combined[:, start:end] *= quenches

    if not no_noise and sensor.noise is not None:
        a, b = sensor.noise.params
        if seed is not None:
            np.random.seed(seed)
        combined = combined + np.random.normal(0.0, combined * a + b, combined.shape)

    return np.arange(length, dtype=float), combined


def write_trace_csv(path: str | Path, time_axis: Any, traces: Any) -> None:
    pd = _require_module("pandas")

    data = {"time_seconds": time_axis}
    for index, trace in enumerate(traces):
        data[f"ts_{index:04d}"] = trace
    pd.DataFrame(data).to_csv(resolve_output_path(path), index=False)


def handle_plot_data_baseline(args: argparse.Namespace) -> int:
    return plot_dataset(load_trace_csv(args.baseline), "Baselines", args.normalize, args.max_traces)


def handle_plot_data_quench(args: argparse.Namespace) -> int:
    return plot_dataset(load_trace_csv(args.quench), "Quenches", args.normalize, args.max_traces)


def handle_plot_generated_baseline(args: argparse.Namespace) -> int:
    np = _require_module("numpy")
    sensor = load_sensor_object(args.sensor)
    traces = sample_baseline_traces(
        sensor.baseline,
        sensor.noise,
        n=args.n,
        length=args.length,
        seed=args.seed,
        with_noise=args.with_noise,
    )
    return plot_trace_array(np.arange(args.length, dtype=float), traces, "Generated Baselines", args.normalize)


def handle_plot_generated_quench(args: argparse.Namespace) -> int:
    sensor = load_sensor_object(args.sensor)
    time_axis, traces = sample_quench_traces(
        sensor.quench,
        n=args.n,
        length=args.length,
        dt=args.dt,
        seed=args.seed,
        concentration=args.concentration,
        density=args.density,
        molecular_weight=args.molecular_weight,
        thickness=args.film_thickness,
        intro_time=args.intro_time,
        intro_duration=args.intro_duration,
        nx=args.nx,
        nt=args.nt,
    )
    return plot_trace_array(time_axis, traces, "Generated Quenches", args.normalize)


def handle_plot_generated_full(args: argparse.Namespace) -> int:
    sensor = load_sensor_object(args.sensor)
    time_axis, traces = sample_full_traces(
        sensor,
        n=args.n,
        length=args.length,
        quench_length=args.quench_length,
        quench_dt=args.quench_dt,
        seed=args.seed,
        concentration=args.concentration,
        density=args.density,
        molecular_weight=args.molecular_weight,
        thickness=args.film_thickness,
        intro_time=args.intro_time,
        intro_duration=args.intro_duration,
        nx=args.nx,
        nt=args.nt,
        quench_start_index=args.quench_start_index,
        no_noise=args.no_noise,
    )
    return plot_trace_array(time_axis, traces, "Generated Full", args.normalize)


def handle_generate_baseline(args: argparse.Namespace) -> int:
    np = _require_module("numpy")
    sensor = load_sensor_object(args.sensor)
    traces = sample_baseline_traces(
        sensor.baseline,
        sensor.noise,
        n=args.n,
        length=args.length,
        seed=args.seed,
        with_noise=args.with_noise,
    )
    write_trace_csv(args.out, np.arange(args.length, dtype=float), traces)
    return 0


def handle_generate_quench(args: argparse.Namespace) -> int:
    sensor = load_sensor_object(args.sensor)
    time_axis, traces = sample_quench_traces(
        sensor.quench,
        n=args.n,
        length=args.length,
        dt=args.dt,
        seed=args.seed,
        concentration=args.concentration,
        density=args.density,
        molecular_weight=args.molecular_weight,
        thickness=args.film_thickness,
        intro_time=args.intro_time,
        intro_duration=args.intro_duration,
        nx=args.nx,
        nt=args.nt,
    )
    write_trace_csv(args.out, time_axis, traces)
    return 0


def handle_generate_full(args: argparse.Namespace) -> int:
    sensor = load_sensor_object(args.sensor)
    time_axis, traces = sample_full_traces(
        sensor,
        n=args.n,
        length=args.length,
        quench_length=args.quench_length,
        quench_dt=args.quench_dt,
        seed=args.seed,
        concentration=args.concentration,
        density=args.density,
        molecular_weight=args.molecular_weight,
        thickness=args.film_thickness,
        intro_time=args.intro_time,
        intro_duration=args.intro_duration,
        nx=args.nx,
        nt=args.nt,
        quench_start_index=args.quench_start_index,
        no_noise=args.no_noise,
    )
    write_trace_csv(args.out, time_axis, traces)
    return 0


def handle_show_quench_params(args: argparse.Namespace) -> int:
    np = _require_module("numpy")
    sensor = load_sensor_object(args.sensor)
    if sensor.quench is None:
        raise SystemExit("Sensor object does not contain a quench model.")

    names = ["D", "kf", "kb", "kq", "a"]
    rows = sensor.quench.parameter_matrix
    if args.max_rows is not None:
        rows = rows[: args.max_rows]

    print(",".join(names))
    for row in rows:
        print(",".join(f"{value:.6g}" for value in row))

    print("\nmeans")
    for name, value in zip(names, np.mean(sensor.quench.parameter_matrix, axis=0)):
        print(f"{name}: {value:.6g}")

    print("\nstds")
    for name, value in zip(names, np.std(sensor.quench.parameter_matrix, axis=0)):
        print(f"{name}: {value:.6g}")
    return 0


def handle_plot_kde(args: argparse.Namespace) -> int:
    sensor = load_sensor_object(args.sensor)
    return plot_kde(sensor.baseline if args.model == "baseline" else sensor.quench, args.model)


def handle_fit_noise(args: argparse.Namespace) -> int:
    sensor = load_or_create_sensor(args.sensor)
    sensor.noise, _ = fit_noise_model(load_trace_csv(args.baseline))
    return save_and_print_sensor(args.sensor, sensor)


def handle_show_object(args: argparse.Namespace) -> int:
    print_sensor_summary(load_sensor_object(args.sensor))
    return 0


def handle_fit_baseline(args: argparse.Namespace) -> int:
    sensor = load_or_create_sensor(args.sensor)
    sensor.baseline = fit_baseline_model(
        load_trace_csv(args.baseline),
        pca_components=args.pca_components,
        exp_components=args.exp_components,
        seed=args.seed,
    )
    return save_and_print_sensor(args.sensor, sensor)


def handle_fit_sensor(args: argparse.Namespace) -> int:
    sensor = load_or_create_sensor(args.sensor)
    baseline_data = load_trace_csv(args.baseline)
    sensor.noise, _ = fit_noise_model(baseline_data)
    sensor.baseline = fit_baseline_model(
        baseline_data,
        pca_components=args.baseline_pca_components,
        exp_components=args.exp_components,
        seed=args.seed,
    )
    sensor.quench = fit_quench_object(
        load_trace_csv(args.quench),
        args,
        pca_components=args.quench_pca_components,
    )
    return save_and_print_sensor(args.sensor, sensor)


def load_quench_options(args: argparse.Namespace) -> tuple[list[float], list[tuple[float, float]]]:
    initial_guess = (
        parse_float_list(args.initial_params, 5, "--initial-params")
        if args.initial_params
        else list(DEFAULT_QUENCH_INITIAL_GUESS)
    )
    bounds = (
        parse_bounds(args.bounds, 5)
        if args.bounds
        else list(DEFAULT_QUENCH_BOUNDS)
    )
    return initial_guess, bounds


def fit_quench_object(
    dataset: Any,
    args: argparse.Namespace,
    pca_components: int | None = None,
) -> QuenchModelObject:
    initial_guess, bounds = load_quench_options(args)
    quench_object = fit_quench_parameters(
        dataset,
        density=args.density,
        molecular_weight=args.molecular_weight,
        thickness=args.film_thickness,
        intro_time=args.intro_time,
        intro_duration=args.intro_duration,
        nx=args.nx,
        nt=args.nt,
        max_traces=args.max_traces,
        seed=args.seed,
        initial_guess=initial_guess,
        bounds=bounds,
    )
    if pca_components is None:
        return quench_object
    return fit_quench_kde(quench_object, pca_components=pca_components)


def handle_fit_quench(args: argparse.Namespace) -> int:
    sensor = load_or_create_sensor(args.sensor)
    sensor.quench = fit_quench_object(
        load_trace_csv(args.quench),
        args,
        pca_components=args.pca_components,
    )
    return save_and_print_sensor(args.sensor, sensor)


def handle_fit_quench_params(args: argparse.Namespace) -> int:
    sensor = load_or_create_sensor(args.sensor)
    sensor.quench = fit_quench_object(load_trace_csv(args.quench), args)
    return save_and_print_sensor(args.sensor, sensor)


def handle_fit_quench_kde(args: argparse.Namespace) -> int:
    sensor = load_sensor_object(args.sensor)
    if sensor.quench is None:
        raise SystemExit("Sensor object does not contain fitted quench parameters.")
    sensor.quench = fit_quench_kde(sensor.quench, pca_components=args.pca_components)
    return save_and_print_sensor(args.sensor, sensor)


def add_output_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", required=True, help="Output CSV path under data/out/.")


def add_sensor_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sensor", required=True, help="Sensor object path under data/out/.")


def add_quench_model_args(
    parser: argparse.ArgumentParser,
    include_seed: bool = True,
) -> None:
    parser.add_argument("--density", type=float, required=True, help="Sensor density used during quench fitting.")
    parser.add_argument("--molecular-weight", type=float, required=True, help="Sensor molecular weight used during quench fitting.")
    parser.add_argument("--film-thickness", type=float, required=True, help="Film thickness used during quench fitting.")
    parser.add_argument("--intro-time", type=float, default=0.0, help="Analyte introduction start time.")
    parser.add_argument("--intro-duration", type=float, default=2.0, help="Analyte introduction duration.")
    parser.add_argument("--nx", type=int, default=30, help="Number of spatial grid points used in the quench simulation.")
    parser.add_argument("--nt", type=int, default=100000, help="Number of time steps used in the quench simulation.")
    parser.add_argument("--max-traces", "--n-traces", type=int, default=None, help="Optional number of quench traces to fit from the CSV.")
    parser.add_argument("--initial-params", default=None, help="Optional comma-separated initial parameters: D,kf,kb,kq,a.")
    parser.add_argument("--bounds", default=None, help="Optional comma-separated bounds as low:high pairs for D,kf,kb,kq,a.")
    if include_seed:
        parser.add_argument("--seed", type=int, default=None, help="Optional random seed used when sampling a subset of quench traces.")


def add_quench_fit_args(parser: argparse.ArgumentParser, include_pca: bool) -> None:
    parser.add_argument("--quench", required=True, help="Quench CSV path.")
    add_sensor_arg(parser)
    add_quench_model_args(parser)
    if include_pca:
        parser.add_argument("--pca-components", type=int, default=2, help="Number of principal components to keep for the fitted quench parameters.")


def add_baseline_fit_args(parser: argparse.ArgumentParser, prefix: str = "") -> None:
    name = f"{prefix}pca-components"
    parser.add_argument(
        f"--{name}",
        dest=f"{prefix.replace('-', '_')}pca_components",
        type=int,
        default=2,
        help="Number of principal components to keep in the baseline model.",
    )
    parser.add_argument(
        "--exp-components",
        type=int,
        default=3,
        help="Number of exponential terms used to fit each PCA component.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for the exponential fitting initialisations.",
    )


def add_quench_runtime_args(parser: argparse.ArgumentParser, include_dt: bool, include_start: bool) -> None:
    if include_dt:
        parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--concentration", type=float, default=1.0)
    parser.add_argument("--density", type=float, default=None)
    parser.add_argument("--molecular-weight", type=float, default=None)
    parser.add_argument("--film-thickness", type=float, default=None)
    parser.add_argument("--intro-time", type=float, default=None)
    parser.add_argument("--intro-duration", type=float, default=None)
    parser.add_argument("--nx", type=int, default=None)
    parser.add_argument("--nt", type=int, default=None)
    if include_start:
        parser.add_argument("--quench-start-index", type=int, default=None)


def add_data_plot_args(parser: argparse.ArgumentParser, kind: str) -> None:
    parser.add_argument(f"--{kind}", required=True, help=f"{kind.capitalize()} CSV path.")
    parser.add_argument("--normalize", action="store_true", help="Plot each trace normalized to its first value.")
    parser.add_argument("--max-traces", type=int, default=None, help="Optional maximum number of traces to plot.")


def add_baseline_generation_args(parser: argparse.ArgumentParser, include_out: bool) -> None:
    add_sensor_arg(parser)
    if include_out:
        add_output_arg(parser)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--with-noise", action="store_true")


def add_full_generation_args(parser: argparse.ArgumentParser, include_out: bool) -> None:
    add_sensor_arg(parser)
    if include_out:
        add_output_arg(parser)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--quench-length", type=int, required=True)
    parser.add_argument("--quench-dt", type=float, default=1.0)
    add_quench_runtime_args(parser, include_dt=False, include_start=True)
    parser.add_argument("--no-noise", action="store_true")


def hide_subcommand(subparsers: Any, name: str) -> None:
    subparsers._choices_actions = [
        action
        for action in subparsers._choices_actions
        if getattr(action, "dest", None) != name
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit and simulate single-sensor models from PL time-series CSV data."
    )
    visible_commands = (
        "{fit-noise,fit-baseline,fit-sensor,fit-quench,fit-quench-params,fit-quench-kde,"
        "plot-data-baseline,plot-data-quench,plot-generated-baseline,"
        "plot-generated-quench,plot-generated-full,save-baseline,save-quench,save-full}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar=visible_commands)

    fit_noise = subparsers.add_parser("fit-noise", help="Fit the noise model from a baseline CSV and write/update a sensor object.")
    fit_noise.add_argument("--baseline", required=True, help="Baseline CSV path.")
    add_sensor_arg(fit_noise)
    fit_noise.set_defaults(handler=handle_fit_noise)

    fit_baseline = subparsers.add_parser("fit-baseline", help="Fit the baseline PCA/KDE model from a baseline CSV and write/update a sensor object.")
    fit_baseline.add_argument("--baseline", required=True, help="Baseline CSV path.")
    add_sensor_arg(fit_baseline)
    add_baseline_fit_args(fit_baseline)
    fit_baseline.set_defaults(handler=handle_fit_baseline)

    fit_sensor = subparsers.add_parser("fit-sensor", help="Fit noise, baseline, quench parameters, and quench KDE in one command.")
    fit_sensor.add_argument("--baseline", required=True, help="Baseline CSV path.")
    fit_sensor.add_argument("--quench", required=True, help="Quench CSV path.")
    add_sensor_arg(fit_sensor)
    add_baseline_fit_args(fit_sensor, prefix="baseline-")
    fit_sensor.add_argument(
        "--quench-pca-components",
        type=int,
        default=2,
        help="Number of principal components to keep for the fitted quench parameters.",
    )
    add_quench_model_args(fit_sensor, include_seed=False)
    fit_sensor.set_defaults(handler=handle_fit_sensor)

    fit_quench = subparsers.add_parser("fit-quench", help="Fit the quench parameter KDE from a quench CSV and write/update a sensor object.")
    add_quench_fit_args(fit_quench, include_pca=True)
    fit_quench.set_defaults(handler=handle_fit_quench)

    fit_quench_params = subparsers.add_parser("fit-quench-params", help="Fit per-trace quench parameters and write/update the sensor object.")
    add_quench_fit_args(fit_quench_params, include_pca=False)
    fit_quench_params.set_defaults(handler=handle_fit_quench_params)

    fit_quench_kde = subparsers.add_parser("fit-quench-kde", help="Fit the quench PCA/KDE from stored quench parameters in a sensor object.")
    add_sensor_arg(fit_quench_kde)
    fit_quench_kde.add_argument("--pca-components", type=int, default=2, help="Number of principal components to keep for the fitted quench parameters.")
    fit_quench_kde.set_defaults(handler=handle_fit_quench_kde)

    plot_data_baseline = subparsers.add_parser("plot-data-baseline", help="Plot traces from a baseline CSV.")
    add_data_plot_args(plot_data_baseline, "baseline")
    plot_data_baseline.set_defaults(handler=handle_plot_data_baseline)

    plot_data_quench = subparsers.add_parser("plot-data-quench", help="Plot traces from a quench CSV.")
    add_data_plot_args(plot_data_quench, "quench")
    plot_data_quench.set_defaults(handler=handle_plot_data_quench)

    plot_generated_baseline = subparsers.add_parser("plot-generated-baseline", help="Plot generated baseline traces from a fitted sensor object.")
    add_baseline_generation_args(plot_generated_baseline, include_out=False)
    plot_generated_baseline.add_argument("--normalize", action="store_true")
    plot_generated_baseline.set_defaults(handler=handle_plot_generated_baseline)

    plot_generated_quench = subparsers.add_parser("plot-generated-quench", help="Plot generated quench traces from a fitted sensor object.")
    add_sensor_arg(plot_generated_quench)
    plot_generated_quench.add_argument("--length", type=int, required=True)
    add_quench_runtime_args(plot_generated_quench, include_dt=True, include_start=False)
    plot_generated_quench.add_argument("--normalize", action="store_true")
    plot_generated_quench.set_defaults(handler=handle_plot_generated_quench)

    plot_generated_full = subparsers.add_parser("plot-generated-full", help="Plot generated full baseline + quench + optional noise traces.")
    add_full_generation_args(plot_generated_full, include_out=False)
    plot_generated_full.add_argument("--normalize", action="store_true")
    plot_generated_full.set_defaults(handler=handle_plot_generated_full)

    save_baseline = subparsers.add_parser("save-baseline", help="Save generated baseline traces from a fitted sensor object to CSV.")
    add_baseline_generation_args(save_baseline, include_out=True)
    save_baseline.set_defaults(handler=handle_generate_baseline)

    save_quench = subparsers.add_parser("save-quench", help="Save generated quench traces from a fitted sensor object to CSV.")
    add_sensor_arg(save_quench)
    add_output_arg(save_quench)
    save_quench.add_argument("--length", type=int, required=True)
    add_quench_runtime_args(save_quench, include_dt=True, include_start=False)
    save_quench.set_defaults(handler=handle_generate_quench)

    save_full = subparsers.add_parser("save-full", help="Save generated full baseline + quench + optional noise traces to CSV.")
    add_full_generation_args(save_full, include_out=True)
    save_full.set_defaults(handler=handle_generate_full)

    show_quench_params = subparsers.add_parser("show-quench-params", help=argparse.SUPPRESS)
    add_sensor_arg(show_quench_params)
    show_quench_params.add_argument("--max-rows", type=int, default=None)
    show_quench_params.set_defaults(handler=handle_show_quench_params)
    hide_subcommand(subparsers, "show-quench-params")

    plot_kde_cmd = subparsers.add_parser("plot-kde", help=argparse.SUPPRESS)
    add_sensor_arg(plot_kde_cmd)
    plot_kde_cmd.add_argument("--model", choices=["baseline", "quench"], required=True, help="Which fitted model to plot.")
    plot_kde_cmd.set_defaults(handler=handle_plot_kde)
    hide_subcommand(subparsers, "plot-kde")

    show_object = subparsers.add_parser("show-object", help=argparse.SUPPRESS)
    add_sensor_arg(show_object)
    show_object.set_defaults(handler=handle_show_object)
    hide_subcommand(subparsers, "show-object")

    generate_baseline = subparsers.add_parser("generate-baseline", help=argparse.SUPPRESS)
    add_baseline_generation_args(generate_baseline, include_out=True)
    generate_baseline.set_defaults(handler=handle_generate_baseline)
    hide_subcommand(subparsers, "generate-baseline")

    generate_quench = subparsers.add_parser("generate-quench", help=argparse.SUPPRESS)
    add_sensor_arg(generate_quench)
    add_output_arg(generate_quench)
    generate_quench.add_argument("--length", type=int, required=True)
    add_quench_runtime_args(generate_quench, include_dt=True, include_start=False)
    generate_quench.set_defaults(handler=handle_generate_quench)
    hide_subcommand(subparsers, "generate-quench")

    generate_full = subparsers.add_parser("generate-full", help=argparse.SUPPRESS)
    add_full_generation_args(generate_full, include_out=True)
    generate_full.set_defaults(handler=handle_generate_full)
    hide_subcommand(subparsers, "generate-full")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
