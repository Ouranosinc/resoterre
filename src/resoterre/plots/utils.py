"""General plotting utilities for Resoterre."""

from collections.abc import Callable
from typing import Any

import matplotlib.pyplot as plt

from resoterre.plots.nd_plots import nd_plot, power_spectrum_plot
from resoterre.plots.violin_plots import violin_plot


FIGURE_FUNCTIONS: dict[str, Callable[..., plt.Figure]] = {
    "nd_plot": nd_plot,
    "power_spectrum": power_spectrum_plot,
    "violin_plot": violin_plot,
}


def figure_dispatcher(
    figure_type: str,
    data: Any,
    title: str,
    figure_kwargs: dict[str, Any] | None = None,
) -> plt.Figure:
    """
    Dispatch the appropriate figure creation function based on the figure type.

    Parameters
    ----------
    figure_type : str
        The type of figure to create.
    data : Any
        The data to be plotted.
    title : str
        The title of the figure.
    figure_kwargs : dict[str, Any], optional
        Additional keyword arguments to pass to the figure creation function.

    Returns
    -------
    plt.Figure
        The created figure.
    """
    try:
        plot_fn = FIGURE_FUNCTIONS[figure_type]
    except KeyError:
        supported = ", ".join(FIGURE_FUNCTIONS.keys())
        raise ValueError(f"Unsupported figure type: {figure_type}. Supported types are: {supported}") from None
    return plot_fn(plot_data=data, title=title, **(figure_kwargs or {}))
