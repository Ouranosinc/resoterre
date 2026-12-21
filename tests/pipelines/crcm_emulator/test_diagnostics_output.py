from pathlib import Path

import numpy as np
import torch
import xarray

from resoterre.config import BasePlotConfig
from resoterre.config.metrics import (
    BiasMapConfig,
    SpatialPowerSpectrumConfig,
    SpatioTemporalDistributionConfig,
    TemporalPowerSpectrumConfig,
)
from resoterre.pipelines.crcm_emulator import diagnostics_output
from resoterre.pipelines.crcm_emulator.diagnostics_output import (
    diagnostic_plot_data,
    diagnostic_title,
    save_diagnostics,
    variable_units,
)
from resoterre.plots.utils import figure_dispatcher


bias_map_config = BiasMapConfig(plot=BasePlotConfig(figure_type="nd_plot", figure_kwargs={"reverse_i": True}))
MAPPING = {
    "bias_map": bias_map_config,
    "tas/bias_map": bias_map_config,
    "tas/bias_map_historical": bias_map_config,
    "tas/bias_map_future": bias_map_config,
}
spectrum_config = TemporalPowerSpectrumConfig(plot=BasePlotConfig(figure_type="power_spectrum"))
SPECTRUM_NAME = f"{spectrum_config.unique_string('tas')}_historical"
# Frequency column, then target and prediction power, which must stay positive on log axes.
SPECTRUM = torch.column_stack([torch.arange(1, 31) / 60, torch.rand(30, 2) + 0.1])


def test_save_diagnostics(tmp_path):
    bias = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    results = {
        "tas/rmse_historical": 1.5,
        "tas/bias_map_historical": bias,
        "pr/other_map_historical": bias + 1,
    }
    paths = save_diagnostics(results, tmp_path, "exp_validation", MAPPING)

    assert sorted(path.name for path in paths) == [
        "exp_validation_diagnostics.nc",
        "exp_validation_tas_bias_map_historical.png",
    ]
    with xarray.open_dataset(tmp_path / "exp_validation_diagnostics.nc", engine="h5netcdf") as dataset:
        assert set(dataset.data_vars) == {"tas_bias_map_historical", "pr_other_map_historical"}
        np.testing.assert_array_equal(dataset["tas_bias_map_historical"].values, bias.numpy())
        assert dataset["tas_bias_map_historical"].attrs["units"] == "K"
        assert dataset["pr_other_map_historical"].attrs["units"] == variable_units("pr/x")


def test_variable_units():
    assert variable_units("tas/bias_map_historical") == "K"
    assert variable_units("unknown_variable/bias_map") is None


def test_save_diagnostics_without_maps(tmp_path):
    assert save_diagnostics({"tas/rmse_historical": 1.5}, tmp_path, "exp", MAPPING) == []
    assert not list(tmp_path.iterdir())


def test_diagnostic_title():
    assert diagnostic_title("tas/bias_map_historical") == "tas/bias_map_historical [K]"
    assert diagnostic_title("unknown_variable/bias_map") == "unknown_variable/bias_map"


def test_save_diagnostics_spectrum_is_a_figure_not_a_map(tmp_path):
    bias = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    results = {"tas/bias_map_historical": bias, SPECTRUM_NAME: SPECTRUM}
    mapping = {**MAPPING, SPECTRUM_NAME: spectrum_config}
    paths = save_diagnostics(results, tmp_path, "exp_validation", mapping)

    assert sorted(path.name for path in paths) == [
        "exp_validation_diagnostics.nc",
        "exp_validation_tas_bias_map_historical.png",
        f"exp_validation_tas_{SPECTRUM_NAME.split('/')[1]}.npy",
        f"exp_validation_tas_{SPECTRUM_NAME.split('/')[1]}.png",
    ]
    with xarray.open_dataset(tmp_path / "exp_validation_diagnostics.nc", engine="h5netcdf") as dataset:
        assert set(dataset.data_vars) == {"tas_bias_map_historical"}


def test_save_diagnostics_only_spectrum(tmp_path):
    paths = save_diagnostics({SPECTRUM_NAME: SPECTRUM}, tmp_path, "exp", {SPECTRUM_NAME: spectrum_config})

    spectrum_file = f"exp_tas_{SPECTRUM_NAME.split('/')[1]}"
    assert sorted(path.name for path in paths) == [f"{spectrum_file}.npy", f"{spectrum_file}.png"]
    assert not (tmp_path / "exp_diagnostics.nc").exists()


def test_save_diagnostics_curve_labels_reach_spectrum_figures_only(tmp_path, monkeypatch):
    legends = {}

    def record_legend(**kwargs):
        figure = figure_dispatcher(**kwargs)
        shown_labels = []
        legend = figure.axes[0].get_legend()
        if legend is not None:
            shown_labels = [text.get_text() for text in legend.get_texts()]
        legends[kwargs["title"]] = shown_labels
        return figure

    monkeypatch.setattr(diagnostics_output, "figure_dispatcher", record_legend)
    bias = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    results = {"tas/bias_map_historical": bias, SPECTRUM_NAME: SPECTRUM}
    mapping = {**MAPPING, SPECTRUM_NAME: spectrum_config}
    labels = ["target (CRCM)", "interpolation baseline"]

    save_diagnostics(results, tmp_path, "baseline", mapping, curve_labels=labels)

    assert legends[diagnostic_title(SPECTRUM_NAME)] == labels
    assert diagnostic_title("tas/bias_map_historical") in legends


def test_save_diagnostics_curves_saved_as_npy(tmp_path):
    spatial_config = SpatialPowerSpectrumConfig(
        plot=BasePlotConfig(figure_type="power_spectrum", figure_kwargs={"domain": "spatial"})
    )
    spatial_name = f"{spatial_config.unique_string('pr')}_future"
    spatial_spectrum = torch.column_stack([torch.arange(1, 9) / (16 * 12.2), torch.rand(8, 2) + 0.1])
    unplotted_config = TemporalPowerSpectrumConfig(stride=4)
    unplotted_name = f"{unplotted_config.unique_string('tas')}_historical"
    bias = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    results = {
        "tas/bias_map_historical": bias,
        SPECTRUM_NAME: SPECTRUM,
        spatial_name: spatial_spectrum,
        unplotted_name: SPECTRUM,
    }
    mapping = {
        **MAPPING,
        SPECTRUM_NAME: spectrum_config,
        spatial_name: spatial_config,
        unplotted_name: unplotted_config,
    }

    paths = save_diagnostics(results, tmp_path, "exp", mapping)

    for name, values in [(SPECTRUM_NAME, SPECTRUM), (spatial_name, spatial_spectrum), (unplotted_name, SPECTRUM)]:
        npy_path = tmp_path / f"exp_{name.replace('/', '_')}.npy"
        assert npy_path in paths
        np.testing.assert_array_equal(np.load(npy_path), values.numpy())
    assert (tmp_path / f"exp_{spatial_name.replace('/', '_')}.png").exists()
    assert not (tmp_path / f"exp_{unplotted_name.replace('/', '_')}.png").exists()
    assert not (tmp_path / "exp_tas_bias_map_historical.npy").exists()


def test_save_diagnostics_spatio_temporal_distributions(tmp_path):
    results = {"tas/spatio_temporal_distribution": torch.arange(200, dtype=torch.float32).reshape(2, 100)}
    config = SpatioTemporalDistributionConfig(reservoir_size=100, plot=BasePlotConfig(figure_type="violin_plot"))
    save_diagnostics(results, tmp_path, "baseline", {"tas/spatio_temporal_distribution": config})
    assert Path(tmp_path, "baseline_tas_spatio_temporal_distribution.png").is_file()


def test_diagnostic_plot_data_converts_only_distribution_samples():
    two_rows = np.arange(8.0).reshape(2, 4)

    curves = diagnostic_plot_data(data=two_rows, result_kind="curves")
    samples = diagnostic_plot_data(data=two_rows, result_kind="distributions_samples")

    assert curves is two_rows
    assert [side["side"] for side in samples] == ["low", "high"]
    np.testing.assert_array_equal(samples[0]["data"], two_rows[0])
