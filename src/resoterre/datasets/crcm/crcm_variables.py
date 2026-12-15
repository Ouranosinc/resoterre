"""Specifications for CRCM variables."""

from collections.abc import Mapping
from typing import Any

from resoterre.config.data import (
    DEFAULT_CLIMATE_VARS_NORMALIZATION_STATS_FILE,
    DEFAULT_NORMALIZATION_STATS_SCENARIO,
)
from resoterre.data_management.variables import VariableHandler, VariableHandlerCollection, read_normalization_stats


KELVIN_TO_CELSIUS_OFFSET = 273.15
SECONDS_PER_DAY = 86400.0

crcm_variables = VariableHandlerCollection()

# Affine target normalizations that do not scale to [-1, 1]: mode -> (required units, scale, shift), with
# y = scale * x + shift. A precipitation flux in kg m-2 s-1 is numerically a depth rate in mm s-1.
_unit_only_normalizations: dict[str, tuple[str, float, float]] = {
    "celsius": ("K", 1.0, -KELVIN_TO_CELSIUS_OFFSET),
    "mm_per_day": ("kg m-2 s-1", SECONDS_PER_DAY, 0.0),
}

# Per-variable z-score affine parameters: variable -> (scale, shift) with y = scale * x + shift, populated from the
# normalization statistics by ``configure_crcm_variables``.
_z_score_normalizations: dict[str, tuple[float, float]] = {}


def configure_crcm_variables(scenario: str, climate_vars_stats_file: str) -> None:
    """
    (Re)build the CRCM variables from the normalization statistics of a scenario.

    The ``crcm_variables`` collection is updated in place, so modules that already imported it see the new values.

    Parameters
    ----------
    scenario : str
        Scenario label of the normalization statistics rows to use.
    climate_vars_stats_file : str
        Name of the climate variables normalization statistics CSV file in the ``data/cnrm_ssp245/data_analysis``
        directory.
    """
    stats = {
        row["variable"]: row
        for row in read_normalization_stats(climate_vars_stats_file, scenario)
        if row["model"] == "crcm"
    }
    # Valid range of the CRCM variables: observed min and max of the normalization statistics.
    valid_range = {name: (float(row["min"]), float(row["max"])) for name, row in stats.items()}
    _z_score_normalizations.clear()
    for name, row in stats.items():
        std = float(row["std"])
        mean = float(row["mean"])
        if std <= 0:
            raise ValueError(f"Cannot compute z_score normalization for '{name}' with non-positive std={std}.")
        _z_score_normalizations[name] = (1.0 / std, -mean / std)
    variable_specs: dict[str, dict[str, Any]] = {
        "tas": {"units": "K", "mean_min": 263.15, "mean_max": 293.15},
        "pr": {
            "units": "kg m-2 s-1",
            "mean_min": 0.00001,
            "mean_max": 0.001,
            "log_normalize": True,
            # 0.1 mm/day
            "normalize_log_offset": 1e-6,
        },
        "uas": {"units": "m s-1", "mean_min": -10.0, "mean_max": 10.0},
        "vas": {"units": "m s-1", "mean_min": -10.0, "mean_max": 10.0},
    }
    crcm_variables.clear()
    for name, spec in variable_specs.items():
        units = spec.pop("units")
        # TODO: use the 99th percentile instead of absolute max for pr
        crcm_variables[name] = VariableHandler(
            name,
            units,
            netcdf_key=name,
            target_cf_units=units,
            min_value=valid_range[name][0],
            max_value=valid_range[name][1],
            normalize_min=valid_range[name][0],
            normalize_max=valid_range[name][1],
            **spec,
        )


configure_crcm_variables(DEFAULT_NORMALIZATION_STATS_SCENARIO, DEFAULT_CLIMATE_VARS_NORMALIZATION_STATS_FILE)


def is_unit_only_normalization(mode: str | None) -> bool:
    """
    Whether a target normalization is affine without scaling to [-1, 1].

    Parameters
    ----------
    mode : str, optional
        Target normalization of a variable.

    Returns
    -------
    bool
        True for ``"celsius"``, ``"mm_per_day"`` and ``"z_score"``.
    """
    return mode in _unit_only_normalizations or mode == "z_score"


def _affine_params(mode: str, variable_name: str | None = None) -> tuple[float, float]:
    """
    Return the ``(scale, shift)`` parameters for an affine target normalization.

    Parameters
    ----------
    mode : str
        Target normalization mode (``"celsius"``, ``"mm_per_day"`` or ``"z_score"``).
    variable_name : str, optional
        CRCM variable name. Required when ``mode == "z_score"``.

    Returns
    -------
    tuple[float, float]
        ``(scale, shift)`` such that ``target = scale * physical + shift``.
    """
    if mode == "z_score":
        if variable_name is None:
            raise ValueError("The 'z_score' target normalization requires 'variable_name'.")
        if variable_name not in _z_score_normalizations:
            raise ValueError(f"No z_score normalization statistics available for CRCM variable '{variable_name}'.")
        return _z_score_normalizations[variable_name]
    if mode not in _unit_only_normalizations:
        raise ValueError(f"Unknown target normalization '{mode}'.")
    _, scale, shift = _unit_only_normalizations[mode]
    return scale, shift


def to_target_units(data: Any, mode: str, variable_name: str | None = None) -> Any:
    """
    Convert data from the units of the CRCM files to the units of an affine target normalization.

    Parameters
    ----------
    data : numpy.ndarray or torch.Tensor
        Data in the units of the CRCM files.
    mode : str
        Affine target normalization: ``"celsius"`` (K to degC), ``"mm_per_day"`` (kg m-2 s-1 to mm/day), or
        ``"z_score"`` (standardized with the variable's training mean and standard deviation).
    variable_name : str, optional
        CRCM variable name, required when ``mode == "z_score"``.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Data in the target units.
    """
    scale, shift = _affine_params(mode, variable_name)
    return data * scale + shift


def from_target_units(data: Any, mode: str, variable_name: str | None = None) -> Any:
    """
    Convert data from the units of an affine target normalization back to the units of the CRCM files.

    Parameters
    ----------
    data : numpy.ndarray or torch.Tensor
        Data in the target units.
    mode : str
        Affine target normalization: ``"celsius"``, ``"mm_per_day"``, or ``"z_score"``.
    variable_name : str, optional
        CRCM variable name, required when ``mode == "z_score"``.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Data in the units of the CRCM files.
    """
    scale, shift = _affine_params(mode, variable_name)
    return (data - shift) / scale


def check_target_normalization(target_normalization: Mapping[str, str]) -> None:
    """
    Check that the target normalization of the CRCM variables is valid.

    Parameters
    ----------
    target_normalization : Mapping[str, str]
        Normalization of each CRCM variable, ``"min_max"``, ``"celsius"`` (tas only), ``"mm_per_day"`` (pr only) or
        ``"z_score"`` (any CRCM variable with normalization statistics).

    Raises
    ------
    ValueError
        If a variable is unknown, the normalization is unknown, or a unit-only normalization is requested for a
        variable that is not in the units it converts from.
    """
    for variable_name, mode in target_normalization.items():
        if variable_name not in crcm_variables:
            raise ValueError(f"target_normalization has an unknown CRCM variable: {variable_name}")
        if mode != "min_max" and not is_unit_only_normalization(mode):
            raise ValueError(f"Unknown target normalization '{mode}' for variable {variable_name}.")
        if mode == "z_score":
            if variable_name not in _z_score_normalizations:
                raise ValueError(f"No z_score normalization statistics available for CRCM variable '{variable_name}'.")
        elif mode in _unit_only_normalizations:
            required_units = _unit_only_normalizations[mode][0]
            if crcm_variables[variable_name].units != required_units:
                raise ValueError(
                    f"The '{mode}' target normalization requires {required_units}, but {variable_name} is not in "
                    f"{required_units}."
                )
