from __future__ import annotations

from typing import Any

from baseline import DEFAULT_KDE_BANDWIDTH, _require_module


def plot_trace_array(time_axis: Any, traces: Any, title: str, normalize: bool) -> int:
    plt = _require_module("matplotlib.pyplot")

    for trace in traces:
        plt.plot(
            time_axis,
            trace / trace[0] if normalize else trace,
            linewidth=0.8,
            alpha=0.8,
            color="black",
        )

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Normalized PL" if normalize else "PL")
    plt.show()
    return 0


def plot_dataset(dataset: Any, title: str, normalize: bool, max_traces: int | None) -> int:
    traces = dataset.traces if max_traces is None else dataset.traces[:max_traces]
    return plot_trace_array(dataset.time, traces, title, normalize)


def plot_kde(model: Any, model_name: str) -> int:
    plt = _require_module("matplotlib.pyplot")
    sns = _require_module("seaborn")

    if model is None:
        raise SystemExit(f"Sensor object does not contain a {model_name} model.")
    if model.scores is None:
        raise SystemExit(f"Sensor object does not contain a fitted {model_name} KDE.")

    scores = model.scores
    if scores.shape[1] == 1:
        sns.kdeplot(
            x=scores[:, 0],
            fill=True,
            color="#4C72B0",
            bw_method=DEFAULT_KDE_BANDWIDTH,
        )
        plt.xlabel(r"$Z_{k=1}^*$")
        plt.ylabel("Density")
    else:
        plt.figure(figsize=(10, 8))
        sns.kdeplot(
            x=scores[:, 0],
            y=scores[:, 1],
            levels=20,
            cmap="Blues",
            fill=True,
            bw_method=DEFAULT_KDE_BANDWIDTH,
            thresh=0.01,
        )
        sns.scatterplot(
            x=scores[:, 0],
            y=scores[:, 1],
            s=30,
            alpha=1.0,
            marker=".",
            color="k",
            edgecolor=None,
        )
        plt.xlabel(r"$Z_{k=1}^*$")
        plt.ylabel(r"$Z_{k=2}^*$")

    plt.title(f"{model_name.capitalize()} KDE")
    plt.tight_layout()
    plt.show()
    return 0
