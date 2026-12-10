import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from resoterre.plots import nd_plots


def test_nd_save_plot_single_value():
    with tempfile.TemporaryDirectory() as tmp_dir:
        figure_file = Path(tmp_dir, "test_plot.png")
        plot_data = np.random.rand(1)
        nd_plots.nd_save_plot(figure_file=figure_file, plot_data=plot_data, title="Test")
        assert figure_file.is_file()


def test_nd_save_plot_1d():
    with tempfile.TemporaryDirectory() as tmp_dir:
        figure_file = Path(tmp_dir, "test_plot.png")
        plot_data = np.random.rand(10)
        nd_plots.nd_save_plot(figure_file=figure_file, plot_data=plot_data, title="Test")
        assert figure_file.is_file()


def test_nd_save_plot_2d():
    with tempfile.TemporaryDirectory() as tmp_dir:
        figure_file = Path(tmp_dir, "test_plot.png")
        plot_data = np.random.rand(10, 10)
        nd_plots.nd_save_plot(figure_file=figure_file, plot_data=plot_data, title="Test")
        assert figure_file.is_file()


def test_nd_plot_2d_symmetric_without_range():
    plot_data = np.array([[-1.0, 0.0], [0.5, 3.0]])
    figure = nd_plots.nd_plot(plot_data, "Test", cmap="RdBu_r", symmetric=True, show_range=False)
    image = figure.axes[0].images[0]
    assert image.get_clim() == (-3.0, 3.0)
    assert image.get_cmap().name == "RdBu_r"
    assert figure.axes[0].get_title() == "Test (2, 2)"


@pytest.mark.parametrize(
    ("nb_of_curves", "expected_labels"),
    [(2, ["target (CRCM)", "prediction"]), (3, ["target (CRCM)", "prediction", "GCM"])],
)  # type: ignore[untyped-decorator]
def test_power_spectrum_plot(nb_of_curves: int, expected_labels: list[str]) -> None:
    frequency = np.arange(1, 31) / 60
    power = np.random.rand(30, nb_of_curves) + 0.1
    plot_data = np.column_stack([frequency, power])

    figure = nd_plots.power_spectrum_plot(plot_data, "Test")

    ax = figure.axes[0]
    lines = ax.get_lines()
    assert [line.get_label() for line in lines] == expected_labels
    np.testing.assert_array_equal(lines[-1].get_xdata(), frequency)
    np.testing.assert_array_equal(lines[-1].get_ydata(), power[:, -1])
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"
    assert ax.get_title() == "Test"
    plt.close(figure)


def test_power_spectrum_plot_custom_labels() -> None:
    plot_data = np.column_stack([np.arange(1, 31) / 60, np.random.rand(30, 2) + 0.1])

    figure = nd_plots.power_spectrum_plot(plot_data, "Test", labels=["target (CRCM)", "interpolation baseline"])

    assert [line.get_label() for line in figure.axes[0].get_lines()] == ["target (CRCM)", "interpolation baseline"]
    plt.close(figure)
