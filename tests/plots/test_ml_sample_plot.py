import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from resoterre.plots.ml_sample_plot import balanced_ml_sample_figure


def subplot_titles(figure: Figure) -> list[str]:
    return sorted(ax.get_title() for ax in figure.axes if ax.get_title())


def test_balanced_ml_sample_figure_channel_names():
    rng = np.random.default_rng(0)
    figure = balanced_ml_sample_figure(
        input_data=rng.random((2, 8, 8)),
        target_data=rng.random((1, 16, 16)),
        output_data=rng.random((1, 16, 16)),
        input_names=["zg850", "psl"],
        target_names=["tas"],
        output_names=["tas"],
    )
    plt.close(figure)
    assert subplot_titles(figure) == [
        "Input: psl",
        "Input: zg850",
        "Output: tas",
        "Target: tas",
    ]


def test_balanced_ml_sample_figure_without_names():
    rng = np.random.default_rng(0)
    figure = balanced_ml_sample_figure(
        input_data=rng.random((2, 8, 8)), target_data=rng.random((1, 8, 8)), output_data=rng.random((1, 8, 8))
    )
    plt.close(figure)
    assert subplot_titles(figure) == ["Input", "Input", "Output", "Target"]


def test_balanced_ml_sample_figure_color_scale():
    input_data = np.stack([np.linspace(-3.0, 2.0, 16).reshape(4, 4), np.full((4, 4), np.nan)])
    target_data = np.array([[[np.nan, -30.0], [35.0, np.inf]]])
    output_data = np.linspace(-50.0, 80.0, 4).reshape(1, 2, 2)

    figure = balanced_ml_sample_figure(
        input_data=input_data,
        target_data=target_data,
        output_data=output_data,
        input_names=["tas", "nan_ch"],
        target_names=["tas"],
        output_names=["tas"],
    )
    clims = {ax.get_title(): ax.collections[0].get_clim() for ax in figure.axes if ax.get_title() and ax.collections}
    plt.close(figure)

    assert clims["Input: tas"] == (-3.0, 2.0)
    assert clims["Target: tas"] == (-30.0, 35.0)
    assert clims["Output: tas"] == (-30.0, 35.0)
