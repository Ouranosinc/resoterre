import tempfile
import warnings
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


def test_log_bin_mean_long_series_is_reduced_to_bins() -> None:
    frequency = np.arange(1, 2001) / 4000
    power = np.column_stack([np.full(2000, 3.0), frequency])

    bin_frequency, bin_power = nd_plots.log_bin_mean(frequency=frequency, power=power, nb_of_bins=60)

    assert len(bin_frequency) <= 60
    assert bin_power.shape == (len(bin_frequency), 2)
    assert np.all(np.diff(bin_frequency) > 0)
    np.testing.assert_allclose(bin_power[:, 0], 3.0)
    # The mean of a power column equal to the frequency is the mean frequency of the bin.
    np.testing.assert_allclose(bin_power[:, 1], bin_frequency)


def test_log_bin_mean_fewer_frequencies_than_bins_keeps_every_point() -> None:
    frequency = np.arange(1, 31) / 60
    power = np.random.rand(30, 2) + 0.1

    bin_frequency, bin_power = nd_plots.log_bin_mean(frequency=frequency, power=power, nb_of_bins=200)

    np.testing.assert_allclose(bin_frequency, frequency)
    np.testing.assert_allclose(bin_power, power)


def legend_labels(ax: plt.Axes) -> list[str]:
    return [text.get_text() for text in ax.get_legend().get_texts()]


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
    assert legend_labels(ax) == expected_labels
    # Raw curves first, then one smoothed curve per label, in the fixed colours.
    lines = ax.get_lines()
    assert len(lines) == 2 * nb_of_curves
    raw_lines = lines[:nb_of_curves]
    smoothed_lines = lines[nb_of_curves:]
    np.testing.assert_array_equal(raw_lines[-1].get_xdata(), frequency)
    np.testing.assert_array_equal(raw_lines[-1].get_ydata(), power[:, -1])
    assert [line.get_label() for line in smoothed_lines] == expected_labels
    assert [line.get_color() for line in smoothed_lines] == nd_plots.SPECTRUM_COLORS[:nb_of_curves]
    assert [line.get_color() for line in raw_lines] == nd_plots.SPECTRUM_COLORS[:nb_of_curves]
    assert raw_lines[0].get_alpha() < smoothed_lines[0].get_alpha()
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"
    assert ax.get_title() == "Test"
    assert figure.axes[-1].get_xlabel() == "frequency [cycles/day]"
    plt.close(figure)


def test_power_spectrum_plot_period_axis() -> None:
    plot_data = np.column_stack([np.arange(1, 31) / 60, np.random.rand(30, 2) + 0.1])

    figure = nd_plots.power_spectrum_plot(plot_data, "Test")

    period_axis = figure.axes[0].child_axes[0]
    assert period_axis.get_xlabel() == "period"
    assert [label.get_text() for label in period_axis.get_xticklabels()] == list(nd_plots.PERIOD_TICKS.values())
    plt.close(figure)


def test_power_spectrum_plot_ratio_panel() -> None:
    frequency = np.arange(1, 31) / 60
    target_power = np.random.rand(30) + 0.1
    plot_data = np.column_stack([frequency, target_power, target_power, 0.5 * target_power])

    figure = nd_plots.power_spectrum_plot(plot_data, "Test")

    assert len(figure.axes) == 2
    ratio_ax = figure.axes[1]
    reference_line, prediction_ratio, gcm_ratio = ratio_ax.get_lines()
    np.testing.assert_allclose(reference_line.get_ydata(), 1.0)
    np.testing.assert_allclose(prediction_ratio.get_ydata(), 1.0)
    np.testing.assert_allclose(gcm_ratio.get_ydata(), 0.5)
    assert prediction_ratio.get_color() == nd_plots.SPECTRUM_COLORS[1]
    assert gcm_ratio.get_color() == nd_plots.SPECTRUM_COLORS[2]
    assert ratio_ax.get_yscale() == "log"
    plt.close(figure)


def test_power_spectrum_plot_single_curve_has_no_ratio_panel() -> None:
    plot_data = np.column_stack([np.arange(1, 31) / 60, np.random.rand(30) + 0.1])

    figure = nd_plots.power_spectrum_plot(plot_data, "Test")

    assert len(figure.axes) == 1
    assert legend_labels(figure.axes[0]) == ["target (CRCM)"]
    plt.close(figure)


def test_power_spectrum_plot_custom_labels() -> None:
    plot_data = np.column_stack([np.arange(1, 31) / 60, np.random.rand(30, 2) + 0.1])

    figure = nd_plots.power_spectrum_plot(plot_data, "Test", labels=["target (CRCM)", "interpolation baseline"])

    assert legend_labels(figure.axes[0]) == ["target (CRCM)", "interpolation baseline"]
    plt.close(figure)


def test_power_spectrum_plot_empty_spectrum_has_no_curves() -> None:
    # A one-day period has no frequency above zero.
    figure = nd_plots.power_spectrum_plot(np.empty((0, 4)), "Test")

    assert len(figure.axes) == 1
    assert figure.axes[0].get_lines() == []
    assert "not enough points" in figure.axes[0].get_title()
    plt.close(figure)


def test_power_spectrum_plot_spatial_domain_axes() -> None:
    wavenumber = np.arange(1, 289) / (576 * 12.2)
    plot_data = np.column_stack([wavenumber, np.random.rand(288, 2) + 0.1])

    figure = nd_plots.power_spectrum_plot(plot_data, "Test", domain="spatial")

    ax = figure.axes[0]
    wavelength_axis = ax.child_axes[0]
    spatial_axes = nd_plots.SPECTRUM_AXES["spatial"]
    assert ax.get_ylabel() == "power spectral density"
    assert figure.axes[-1].get_xlabel() == "wavenumber [cycles/km]"
    assert wavelength_axis.get_xlabel() == "wavelength"
    assert [label.get_text() for label in wavelength_axis.get_xticklabels()] == list(spatial_axes["top_ticks"].values())
    plt.close(figure)


def test_power_spectrum_plot_default_domain_is_temporal() -> None:
    plot_data = np.column_stack([np.arange(1, 31) / 60, np.random.rand(30, 2) + 0.1])

    figure = nd_plots.power_spectrum_plot(plot_data, "Test")

    assert figure.axes[0].get_ylabel() == "power"
    assert figure.axes[-1].get_xlabel() == "frequency [cycles/day]"
    assert figure.axes[0].child_axes[0].get_xlabel() == "period"
    plt.close(figure)


def test_log_bin_mean_ignores_nan_rows_of_a_curve() -> None:
    # Two bins: edges 1, 2.83, 8, so frequencies 1-2 go to the first bin and 3-8 to the second.
    frequency = np.arange(1.0, 9.0)
    power = np.column_stack([np.arange(1.0, 9.0), np.arange(1.0, 9.0)])
    power[4:, 1] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, bin_power = nd_plots.log_bin_mean(frequency=frequency, power=power, nb_of_bins=2)

    np.testing.assert_allclose(bin_power[:, 0], [1.5, 5.5])
    # The second bin straddles the end of the curve: it keeps the mean of its finite rows (3 and 4).
    np.testing.assert_allclose(bin_power[:, 1], [1.5, 3.5])


def test_log_bin_mean_all_nan_bin_stays_nan_without_warning() -> None:
    frequency = np.arange(1.0, 9.0)
    power = np.column_stack([np.arange(1.0, 9.0), np.arange(1.0, 9.0)])
    power[2:, 1] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, bin_power = nd_plots.log_bin_mean(frequency=frequency, power=power, nb_of_bins=2)

    assert bin_power[0, 1] == 1.5
    assert np.isnan(bin_power[1, 1])


def test_power_spectrum_plot_gcm_column_padded_with_nan() -> None:
    nb_of_rows = 288
    nb_of_gcm_rows = 36
    wavenumber = np.arange(1, nb_of_rows + 1) / (576 * 12.2)
    power = np.random.rand(nb_of_rows, 3) + 0.1
    power[nb_of_gcm_rows:, 2] = np.nan
    plot_data = np.column_stack([wavenumber, power])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figure = nd_plots.power_spectrum_plot(plot_data, "Test", domain="spatial")

    ax = figure.axes[0]
    assert legend_labels(ax) == ["target (CRCM)", "prediction", "GCM"]
    gcm_smoothed = ax.get_lines()[-1]
    gcm_x = np.asarray(gcm_smoothed.get_xdata())
    gcm_y = np.asarray(gcm_smoothed.get_ydata())
    assert np.isfinite(gcm_y).any()
    assert gcm_x[np.isfinite(gcm_y)].max() >= wavenumber[nb_of_gcm_rows - 1] * 0.9
    assert np.isnan(gcm_y[gcm_x > wavenumber[nb_of_gcm_rows + 5]]).all()
    plt.close(figure)
