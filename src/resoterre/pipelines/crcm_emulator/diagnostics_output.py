"""Save the non-single-valued metrics (e.g. bias maps, power spectra) of the CRCM emulator evaluations to disk."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray

from resoterre.config import BaseMetricConfig
from resoterre.datasets.crcm.crcm_variables import crcm_variables
from resoterre.plots.utils import figure_dispatcher


def file_safe_name(name: str) -> str:
    """
    Make a result name, e.g. ``tas/bias_map_historical``, usable in a file name and as a NetCDF variable name.

    Parameters
    ----------
    name : str
        Name of the result, as ``<variable>/<metric>_<key>``.

    Returns
    -------
    str
        The name with "/" replaced by "_".
    """
    return name.replace("/", "_")


def variable_units(name: str) -> str | None:
    """
    Get the units of the variable of a result name.

    Parameters
    ----------
    name : str
        Result name (``<variable>/<metric>_<key>``).

    Returns
    -------
    str | None
        The units of the variable, None if the variable is unknown.
    """
    try:
        return str(crcm_variables[name.split("/")[0]].units)
    except KeyError:
        return None


def diagnostic_title(name: str) -> str:
    """
    Get the figure title of a result, shared by the training figures and the saved figures.

    Parameters
    ----------
    name : str
        Result name (``<variable>/<metric>_<key>``).

    Returns
    -------
    str
        The name, followed by the units of the variable when known.
    """
    units = variable_units(name)
    return f"{name} [{units}]" if units else name


def diagnostic_plot_data(data: np.ndarray, result_kind: str) -> Any:
    """
    Get the data passed to the figure function of a result, from the kind of result.

    Parameters
    ----------
    data : np.ndarray
        Result values.
    result_kind : str
        ``result_kind`` of the metric configuration.

    Returns
    -------
    Any
        For ``"distributions_samples"`` (target and output samples, shape (2, samples)), the two sides of the violin
        plot; otherwise ``data`` unchanged.

    Notes
    -----
    The choice follows the metric configuration, not the shape: a power spectrum can also have 2 rows.
    """
    if result_kind != "distributions_samples":
        return data
    violin_sides = [
        {"data": data[0, :], "side": "low", "color": "red", "label": "Target"},
        {"data": data[1, :], "side": "high", "color": "dodgerblue", "label": "Output"},
    ]
    return violin_sides


def diagnostic_plot_kwargs(name: str, figure_type: str | None) -> dict[str, str]:
    """
    Get the keyword arguments for the diagnostic plot of a result.

    Parameters
    ----------
    name : str
        Result name (``<variable>/<metric>_<key>``).
    figure_type : str or None
        Type of the plot.

    Returns
    -------
    dict[str, str]
        Keyword arguments for the plot.
    """
    name_split = name.split("/")
    variable_units_str = variable_units(name) or ""
    if figure_type == "violin_plot":
        return {"title": name_split[1], "ylabel": f"{name_split[0]} ({variable_units_str})"}
    return {"title": diagnostic_title(name)}


def save_diagnostics(
    results: dict[str, Any],
    output_directory: Path,
    prefix: str,
    metric_mapping: dict[str, BaseMetricConfig],
    curve_labels: list[str] | None = None,
) -> list[Path]:
    """
    Save the two-dimensional results: maps in a NetCDF file, curves as numpy arrays, figures when configured.

    Parameters
    ----------
    results : dict[str, Any]
        Results by name (``<variable>/<metric>_<key>``). Single-valued results are ignored.
    output_directory : Path
        Directory of the output files.
    prefix : str
        Prefix of the output files.
    metric_mapping : dict[str, BaseMetricConfig]
        Metric config by result name. Its ``result_kind`` tells maps from other results (e.g. power spectra).
        Results that are not in the mapping are treated as maps and saved in the NetCDF file only.
    curve_labels : list[str], optional
        Labels of the curves in the figures of ``"curves"`` results (e.g. power spectra), replacing the defaults of
        the figure function. Used to label the interpolation baseline as such instead of "prediction".

    Returns
    -------
    list[Path]
        The files written, empty if there are no two-dimensional results.

    Notes
    -----
    The NetCDF file ``<prefix>_diagnostics.nc`` has one variable per map, named ``<variable>_<metric>_<key>``, with
    dimensions (rlat, rlon). It is not written when there are no maps. Each ``"curves"`` result is saved unsmoothed
    as ``<prefix>_<variable>_<metric>_<key>.npy``, of shape (N, 1 + curves), whatever its plot config. The figures
    are saved as ``<prefix>_<variable>_<metric>_<key>.png``.
    """
    two_dimensional_results = {
        name: value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        for name, value in results.items()
        if not isinstance(value, (int, float)) and np.ndim(value) == 2
    }
    if not two_dimensional_results:
        return []
    maps = {}
    curves = {}
    for name, data in two_dimensional_results.items():
        kind = "map"
        if name in metric_mapping:
            kind = metric_mapping[name].result_kind
        if kind == "map":
            maps[name] = data
        if kind == "curves":
            curves[name] = data
    output_directory.mkdir(parents=True, exist_ok=True)
    paths = []
    if maps:
        dataset = xarray.Dataset(
            {
                file_safe_name(name): (
                    ("rlat", "rlon"),
                    data,
                    {"units": units} if (units := variable_units(name)) else {},
                )
                for name, data in maps.items()
            }
        )
        path_netcdf = Path(output_directory, f"{prefix}_diagnostics.nc")
        dataset.to_netcdf(path_netcdf, engine="h5netcdf")
        paths.append(path_netcdf)
    for name, data in curves.items():
        path_curves = Path(output_directory, f"{prefix}_{file_safe_name(name)}.npy")
        np.save(path_curves, data)
        paths.append(path_curves)
    for name, data in two_dimensional_results.items():
        if metric_mapping.get(name) is None:
            continue
        metric_config = metric_mapping[name]
        if metric_config.plot is None or metric_config.plot.figure_type is None:
            continue
        plot_kwargs = diagnostic_plot_kwargs(name, metric_config.plot.figure_type)
        figure_kwargs = dict(metric_config.plot.figure_kwargs)
        if curve_labels is not None and metric_config.result_kind == "curves":
            figure_kwargs["labels"] = curve_labels
        plot_data = diagnostic_plot_data(data=data, result_kind=metric_config.result_kind)
        figure = figure_dispatcher(
            figure_type=metric_config.plot.figure_type,
            data=plot_data,
            title=diagnostic_title(name),
            figure_kwargs={
                **figure_kwargs,
                **{k: v for k, v in plot_kwargs.items() if k != "title"},
            },
        )
        path_figure = Path(output_directory, f"{prefix}_{file_safe_name(name)}.png")
        figure.savefig(path_figure)
        plt.close(figure)
        paths.append(path_figure)
    return paths
