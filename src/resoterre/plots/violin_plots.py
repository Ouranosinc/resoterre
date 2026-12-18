"""Module for violin plots of distribution data (1D) using Matplotlib."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def set_violin_properties(
    violin: dict[Any, Any],
    color: str,
    alpha: float = 1.0,
    fixed_min: float | None = None,
    fixed_max: float | None = None,
) -> None:
    """
    Set the properties of a violin plot.

    Parameters
    ----------
    violin : dict[Any, Any]
        The violin plot object returned by `ax.violinplot`.
    color : str
        Color of the violin.
    alpha : float
        Transparency of the violin, by default 1.0.
    fixed_min : float, optional
        Fixed minimum value for the violin, by default None.
    fixed_max : float, optional
        Fixed maximum value for the violin, by default None.
    """
    violin["bodies"][0].set_facecolor(color)
    violin["bodies"][0].set_alpha(alpha)
    for key in ["cmins", "cmaxes", "cbars"]:
        violin[key].set_color(color)
        violin[key].set_alpha(alpha)

    for key, extremum in [("cmins", fixed_min), ("cmaxes", fixed_max)]:
        if extremum is None:
            continue
        segments = violin[key].get_segments()
        segments[0][:, 1] = extremum
        violin[key].set_segments(segments)
    segments = violin["cbars"].get_segments()
    if fixed_min is not None:
        segments[0][0, 1] = fixed_min
    if fixed_max is not None:
        segments[0][1, 1] = fixed_max
    if fixed_min is not None or fixed_max is not None:
        violin["cbars"].set_segments(segments)


def plot_violin(
    ax: plt.Axes,
    data: np.ndarray,
    positions: list[float],
    widths: float = 0.4,
    side: str = "both",
    color: str = "grey",
    alpha: float = 1.0,
    fixed_min: float | None = None,
    fixed_max: float | None = None,
    sampling_threshold: int | None = None,
) -> Any:
    """
    Plot a single violin plot on the given axis.

    Parameters
    ----------
    ax : plt.Axes
        The axis to plot the violin on.
    data : np.ndarray
        The data to plot.
    positions : list[float]
        Positions of the violins on the x-axis.
    widths : float
        Width of the violins.
    side : str
        Side of the violin to plot ("low", "high", "both").
    color : str
        Color of the violin.
    alpha : float
        Transparency of the violin.
    fixed_min : float, optional
        Fixed minimum value for the violin, by default None.
    fixed_max : float, optional
        Fixed maximum value for the violin, by default None.
    sampling_threshold : int, optional
        Threshold for triggering sampling of the data points in the violin plot.

    Returns
    -------
    Any
        The violin plot object returned by `ax.violinplot`.
    """
    if sampling_threshold is not None and len(data) > sampling_threshold:
        if fixed_min is None:
            fixed_min = np.min(data)
        if fixed_max is None:
            fixed_max = np.max(data)
        rng = np.random.default_rng(seed=42)
        data = rng.choice(data, size=sampling_threshold, replace=False)
    violin = ax.violinplot([data], positions=positions, widths=widths, side=side, showextrema=True)
    set_violin_properties(violin, color, alpha, fixed_min=fixed_min, fixed_max=fixed_max)
    if fixed_min is not None or fixed_max is not None:
        current_y_min, current_y_max = ax.get_ylim()
        y_range = current_y_max - current_y_min
        if fixed_min is not None and fixed_min < current_y_min:
            current_y_min = fixed_min - 0.01 * y_range
        if fixed_max is not None and fixed_max > current_y_max:
            current_y_max = fixed_max + 0.01 * y_range
        ax.set_ylim(current_y_min, current_y_max)
    return violin


def plot_violins(
    ax: plt.Axes,
    violins_d: dict[str, Any],
    widths: float = 0.4,
    x_label_rotation: float = 45,
    sampling_threshold: int | None = None,
) -> None:
    """
    Plot multiple violin plots on the given axis.

    Parameters
    ----------
    ax : plt.Axes
        The axis to plot the violins on.
    violins_d : dict[str, Any]
        Dictionary containing violin plot data and metadata.
    widths : float
        Width of the violins.
    x_label_rotation : float
        Rotation angle for the x-axis labels.
    sampling_threshold : int, optional
        Threshold for triggering sampling of the data points in the violin plot.

    Notes
    -----
    The order of violins in `violins_d["violins"]` affects the z-ordering on the plot.
    """
    # ToDo: these should be objects, not custom dict
    # ToDo: multi label color?
    colors_dict: dict[str, str] = {}
    labels_dict: dict[str, list[str]] = {"low": [], "high": [], "both": []}
    for d in violins_d["violins"]:
        _ = plot_violin(
            ax,
            d["data"],
            positions=[1],
            widths=widths,
            side=d["side"],
            color=d["color"],
            alpha=d.get("alpha", 1.0),
            fixed_min=d.get("fixed_min"),
            fixed_max=d.get("fixed_max"),
            sampling_threshold=sampling_threshold,
        )
        colors_dict[d["side"]] = d["color"]  # This can be overwritten across individual violin on one side
        labels_dict[d["side"]].append(d["label"])

    x_ticks = []
    labels = []
    colors = []
    for side, x_position in [("low", 0.9), ("both", 1.0), ("high", 1.1)]:
        if not labels_dict[side]:
            continue
        x_ticks.append(x_position)
        labels.append("\n".join(labels_dict[side]))
        colors.append(colors_dict[side])
    ax.set_xticks(x_ticks, labels, rotation=x_label_rotation, ha="right")
    for label, color in zip(ax.get_xticklabels(), colors, strict=True):
        label.set_color(color)
    ax.set_xlim(0.75, 1.25)
    ax.set_ylabel(violins_d["ylabel"])
    ax.set_title(violins_d["title"])


# ToDo: plot_data structure deserves a class?
def violin_fig_plot(
    fig: plt.Figure, plot_data: list[dict[str, Any]], title: str, ylabel: str, sampling_threshold: int | None = None
) -> None:
    """
    Create a violin plot figure with the given data and labels.

    Parameters
    ----------
    fig : plt.Figure
        The figure to add the violin plot to.
    plot_data : list[dict[str, Any]]
        List of dictionaries containing violin plot data and metadata.
    title : str
        Title of the plot.
    ylabel : str
        Label for the y-axis.
    sampling_threshold : int, optional
        Threshold for triggering sampling of the data points in the violin plot.
    """
    ax = fig.add_subplot(1, 1, 1)
    plot_violins(
        ax=ax,
        violins_d={"violins": plot_data, "ylabel": ylabel, "title": title},
        x_label_rotation=45,
        sampling_threshold=sampling_threshold,
    )


def violin_plot(
    plot_data: list[dict[str, Any]], title: str, ylabel: str, sampling_threshold: int | None = None
) -> plt.Figure:
    """
    Create a violin plot figure with the given data and labels.

    Parameters
    ----------
    plot_data : list[dict[str, Any]]
        List of dictionaries containing violin plot data and metadata.
    title : str
        Title of the plot.
    ylabel : str
        Label for the y-axis.
    sampling_threshold : int, optional
        Threshold for triggering sampling of the data points in the violin plot.

    Returns
    -------
    plt.Figure
        The created figure containing the violin plot.
    """
    fig = plt.figure(figsize=(4, 8), layout="constrained")
    violin_fig_plot(fig, plot_data, title, ylabel, sampling_threshold)
    return fig
