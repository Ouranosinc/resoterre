"""Module for loading CRCM emulator data from zarr files."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray
from torch.utils import data as td

from resoterre.config.data import DEFAULT_EMISSION_NAMES
from resoterre.data_management.cftime_utils import decode_times_as_cftime, get_intersection_slices
from resoterre.datasets.cmip6.cmip6_utils import gcm_variable_levels
from resoterre.datasets.cmip6.cmip6_variables import cmip6_variables
from resoterre.datasets.crcm.crcm_variables import (
    check_target_normalization,
    crcm_variables,
    is_unit_only_normalization,
    to_target_units,
)
from resoterre.ml.data_loader_utils import normalize


logger = logging.getLogger(__name__)

# Cyclical date encoding (sin, cos), the greenhouse gases come in addition
NUM_DATE_LINEAR_INPUTS = 2


class CRCMEmulatorDataset(td.Dataset):  # type: ignore[misc]
    """
    Dataset for the CRCM emulator, which loads GCM and CRCM data from zarr files.

    Parameters
    ----------
    path_gcm_preprocessing : Path | str
        Path to the GCM preprocessing directory.
    path_crcm_preprocessing : Path | str
        Path to the CRCM preprocessing directory.
    simulations : list[list[str]]
        List of lists of GCM simulation to preprocess. Each simulation has the form
        [gcm_name, emission_scenario, ensemble_member].
    gcm_variables : list[str]
        List of GCM variable names.
    crcm_variables : list[str]
        List of CRCM variable names.
    time_periods : list[Any]
        List of time periods to consider. Each time period is a tuple of start and end times.
    keep_3d_variables : bool
        Whether to keep 3D variables structure in the dataset.
    normalize : bool
        Whether to normalize the data using known min, max, and log normalization parameters.
    max_open_datasets : int
        Maximum number of open xarray datasets to cache.
    experiment_name : str
        Name of the experiment.
    emission_names : list[str], optional
        Names of the greenhouse gas forcings, ``DEFAULT_EMISSION_NAMES`` if not provided.
    target_normalization : Mapping[str, str], optional
        Normalization of each CRCM variable as a target, ``"min_max"``, ``"celsius"``, ``"mm_per_day"`` or
        ``"z_score"``. Variables
        that are not listed use ``"min_max"``. Only applied if ``normalize`` is True.
    """

    def __init__(
        self,
        path_gcm_preprocessing: Path | str,
        path_crcm_preprocessing: Path | str,
        simulations: list[list[str]],
        gcm_variables: list[str],
        crcm_variables: list[str],
        time_periods: list[Any],
        keep_3d_variables: bool = False,
        normalize: bool = True,
        max_open_datasets: int = 2,
        experiment_name: str = "",
        emission_names: list[str] | None = None,
        target_normalization: Mapping[str, str] | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.path_gcm_preprocessing = path_gcm_preprocessing
        self.path_crcm_preprocessing = path_crcm_preprocessing
        self.gcm_variables = gcm_variables
        self.crcm_variables = crcm_variables
        self.valid_time_idx: dict[str, list[tuple[int, int]]] = {}
        self.gcm_zarr = {}
        self.crcm_zarr = {}
        self.gcm_open_dataset: dict[str, xarray.Dataset] = {}
        self.crcm_open_dataset: dict[str, xarray.Dataset] = {}
        self.keep_3d_variables = keep_3d_variables
        self.normalize = normalize
        self.target_normalization = target_normalization or {}
        check_target_normalization(self.target_normalization)
        if max_open_datasets < 1:
            raise ValueError(f"max_open_datasets must be at least 1, got {max_open_datasets}.")
        self.max_open_datasets = max_open_datasets
        # Only using 850 hPa level for the mask
        self.mask_dimensions = 0
        for variable_name in self.gcm_variables:
            if variable_name in gcm_variable_levels and gcm_variable_levels[variable_name]["level"] == 85000.0:
                self.mask_dimensions = 1
                break
        self.num_input_channels = len(gcm_variables) + self.mask_dimensions
        self.num_output_channels = len(crcm_variables)
        self.emission_names = list(DEFAULT_EMISSION_NAMES if emission_names is None else emission_names)
        self.num_linear_inputs = NUM_DATE_LINEAR_INPUTS + len(self.emission_names)
        for simulation in simulations:
            gcm_str = f"{simulation[0]}_{simulation[1]}_{simulation[2]}"
            self.valid_time_idx[gcm_str] = []

            self.gcm_zarr[gcm_str] = Path(path_gcm_preprocessing, f"crcm_emulator_input_{gcm_str}.zarr")
            self.crcm_zarr[gcm_str] = Path(path_crcm_preprocessing, f"crcm_emulator_output_{gcm_str}.zarr")

            xarray_dataset_gcm = self.get_open_dataset("gcm", gcm_str)
            xarray_dataset_crcm = self.get_open_dataset("crcm", gcm_str)

            variables_in_gcm_zarr = xarray_dataset_gcm["variable_names"].values.tolist()
            variables_in_crcm_zarr = xarray_dataset_crcm["variable_names"].values.tolist()

            gcm_variable_idx = [variables_in_gcm_zarr.index(variable_name) for variable_name in gcm_variables]
            crcm_variable_idx = [variables_in_crcm_zarr.index(variable_name) for variable_name in crcm_variables]
            for start, end in time_periods:
                slices = get_intersection_slices(xarray_dataset_gcm, xarray_dataset_crcm, start=start, end=end)
                if slices is None:
                    raise RuntimeError(f"No common GCM and CRCM days for {gcm_str} between {start} and {end}.")
                gcm_slice, crcm_slice = slices
                gcm_computed = xarray_dataset_gcm["is_computed"][gcm_variable_idx, gcm_slice].values.all(axis=0)
                crcm_computed = xarray_dataset_crcm["is_computed"][crcm_variable_idx, crcm_slice].values.all(axis=0)
                for i in np.flatnonzero(gcm_computed & crcm_computed):
                    self.valid_time_idx[gcm_str].append((gcm_slice.start + int(i), crcm_slice.start + int(i)))
        self.valid_idx = []
        for key, value in self.valid_time_idx.items():
            for x, y in value:
                self.valid_idx.append((key, x, y))

    def __getstate__(self) -> dict[str, Any]:
        """
        Return picklable dataset state without open xarray handles.

        Returns
        -------
        dict[str, Any]
            Dataset attribute dictionary with empty open-dataset caches.
        """
        state = self.__dict__.copy()
        state["gcm_open_dataset"] = {}
        state["crcm_open_dataset"] = {}
        return state

    def close(self) -> None:
        """Close all cached open xarray datasets and clear the caches."""
        for ds in self.gcm_open_dataset.values():
            ds.close()
        self.gcm_open_dataset.clear()
        for ds in self.crcm_open_dataset.values():
            ds.close()
        self.crcm_open_dataset.clear()

    def __len__(self) -> int:
        """
        Return the total number of valid time indices across all simulations.

        Returns
        -------
        int
            Total number of valid time indices.
        """
        return len(self.valid_idx)

    def get_open_dataset(self, dataset_type: str, key: str) -> xarray.Dataset:
        """
        Get an open xarray dataset for the specified dataset type and key.

        Maintains an LRU cache bounded by ``max_open_datasets``.

        Parameters
        ----------
        dataset_type : str
            Type of the dataset ("gcm" or "crcm").
        key : str
            Key identifying the dataset.

        Returns
        -------
        xarray.Dataset
            The open xarray dataset corresponding to the specified type and key.
        """
        if dataset_type == "gcm":
            open_datasets = self.gcm_open_dataset
            zarr_paths = self.gcm_zarr
        elif dataset_type == "crcm":
            open_datasets = self.crcm_open_dataset
            zarr_paths = self.crcm_zarr
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        if key in open_datasets:
            open_datasets[key] = open_datasets.pop(key)
            return open_datasets[key]

        if len(open_datasets) >= self.max_open_datasets:
            oldest_key = next(iter(open_datasets))
            open_datasets[oldest_key].close()
            del open_datasets[oldest_key]
        open_datasets[key] = xarray.open_dataset(zarr_paths[key], engine="zarr", decode_times=decode_times_as_cftime)
        return open_datasets[key]

    def read_gcm_cells(self, variable: str, cells_i: np.ndarray, cells_j: np.ndarray) -> torch.Tensor | None:
        """
        Read the raw GCM series of the dataset's period at the given cells.

        Parameters
        ----------
        variable : str
            Name of the GCM variable.
        cells_i : np.ndarray
            Indices of the GCM cells along rlat.
        cells_j : np.ndarray
            Indices of the GCM cells along rlon.

        Returns
        -------
        torch.Tensor | None
            Series of shape (days, len(cells_i), len(cells_j)), or None if the variable is missing from a GCM zarr of
            the period.

        Notes
        -----
        The days are those of ``valid_time_idx``, the simulations joined end to end in the order the unshuffled loader
        yields them. The values are read before any normalization, so they are in physical units.
        """
        series_parts = []
        for gcm_str, time_pairs in self.valid_time_idx.items():
            # Every simulation has an entry, empty when it has no day in this period.
            if not time_pairs:
                continue
            gcm_dataset = self.get_open_dataset("gcm", gcm_str)
            if variable not in gcm_dataset:
                return None
            gcm_indices = [gcm_idx for gcm_idx, _ in time_pairs]
            gcm_variable = gcm_dataset[variable]
            time_dim, i_dim, j_dim = gcm_variable.dims
            part = gcm_variable.isel({time_dim: gcm_indices, i_dim: cells_i, j_dim: cells_j}).values
            series_parts.append(part)
        series = torch.from_numpy(np.concatenate(series_parts, axis=0))
        return series

    def input_first_block_as_2d_channels(self, xarray_dataset_gcm: xarray.Dataset, gcm_idx: int) -> np.ndarray:
        """
        Get the first block of input data as 2D channels.

        Parameters
        ----------
        xarray_dataset_gcm : xarray.Dataset
            The open xarray dataset for the GCM data.
        gcm_idx : int
            Index of the time step in the GCM dataset.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing the input first block as 2D channels under the key "input_first_block".
        """
        input_first_block = np.zeros(0)  # placeholder
        for i, variable_name in enumerate(self.gcm_variables):
            xarray_variable = xarray_dataset_gcm[variable_name]
            if input_first_block.size == 0:
                input_first_block = np.zeros(
                    (
                        len(self.gcm_variables) + self.mask_dimensions,
                        xarray_variable.shape[1],
                        xarray_variable.shape[2],
                    ),
                    dtype=np.float32,
                )
            gcm_data = xarray_variable.isel(time=gcm_idx).values
            gcm_mask = np.isnan(gcm_data)
            if np.any(gcm_mask):
                logger.warning(
                    "NaN values found in GCM variable %s at time index %s. Replacing with 0.", variable_name, gcm_idx
                )
                gcm_data[gcm_mask] = 0.0
            if self.normalize:
                gcm_data = normalize(
                    gcm_data,
                    valid_min=cmip6_variables[variable_name].normalize_min,
                    valid_max=cmip6_variables[variable_name].normalize_max,
                    log_normalize=cmip6_variables[variable_name].log_normalize,
                    log_offset=cmip6_variables[variable_name].normalize_log_offset,
                )
            input_first_block[i, :, :] = gcm_data
        if self.mask_dimensions == 1:
            mask_data = xarray_dataset_gcm["mask_850"].isel(time=gcm_idx).values.astype(np.float32)
            input_first_block[len(self.gcm_variables), :, :] = mask_data
        return {"input_first_block": input_first_block}

    def input_first_block_as_3d(self, xarray_dataset_gcm: xarray.Dataset, gcm_idx: int) -> dict[str, np.ndarray]:
        """
        Get the first block of input data as 3D fields for variables with vertical levels.

        Parameters
        ----------
        xarray_dataset_gcm : xarray.Dataset
            The open xarray dataset for the GCM data.
        gcm_idx : int
            Index of the time step in the GCM dataset.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing the input first block as 3D channels.
        """
        # Currently expects 3d variables to be ordered in self.gcm_variables
        # This involves reversing the vertical level separation in the source files, not ideal but acceptable for now.
        # Only using 850 hPa level for the mask
        input_first_block = {}
        vertical_level_counts: dict[str, int] = {}
        num_2d_channels = 0
        for variable_name in self.gcm_variables:
            variable_handle = cmip6_variables[variable_name]
            key = variable_handle.netcdf_key
            if key != variable_name:
                vertical_level_counts[key] = vertical_level_counts.get(key, 0) + 1
            else:
                num_2d_channels += 1
        num_2d_channels += sum([v for v in vertical_level_counts.values() if v == 1])
        idx_2d = 0
        for variable_name in self.gcm_variables:
            variable_handle = cmip6_variables[variable_name]
            key = variable_handle.netcdf_key
            xarray_variable = xarray_dataset_gcm[variable_name]
            input_key = f"input_first_block_{key}"
            if key in vertical_level_counts and vertical_level_counts[key] > 1:
                if input_key not in input_first_block:
                    input_first_block[input_key] = np.zeros(
                        (vertical_level_counts[key], xarray_variable.shape[1], xarray_variable.shape[2]),
                        dtype=np.float32,
                    )
            elif "input_first_block_2d" not in input_first_block:
                input_first_block["input_first_block_2d"] = np.zeros(
                    (num_2d_channels + self.mask_dimensions, xarray_variable.shape[1], xarray_variable.shape[2]),
                    dtype=np.float32,
                )
            gcm_data = xarray_variable.isel(time=gcm_idx).values
            gcm_mask = np.isnan(gcm_data)
            gcm_data[gcm_mask] = 0.0
            if self.normalize:
                gcm_data = normalize(
                    gcm_data,
                    valid_min=cmip6_variables[variable_name].normalize_min,
                    valid_max=cmip6_variables[variable_name].normalize_max,
                    log_normalize=cmip6_variables[variable_name].log_normalize,
                    log_offset=cmip6_variables[variable_name].normalize_log_offset,
                )
            if input_key in input_first_block:
                input_first_block[input_key][-vertical_level_counts[key], :, :] = gcm_data
                vertical_level_counts[key] -= 1
            else:
                if self.normalize:
                    gcm_data = normalize(
                        gcm_data,
                        valid_min=cmip6_variables[variable_name].normalize_min,
                        valid_max=cmip6_variables[variable_name].normalize_max,
                        log_normalize=cmip6_variables[variable_name].log_normalize,
                        log_offset=cmip6_variables[variable_name].normalize_log_offset,
                    )
                input_first_block["input_first_block_2d"][idx_2d, :, :] = gcm_data
                idx_2d += 1
        if self.mask_dimensions == 1:
            mask_data = xarray_dataset_gcm["mask_850"].isel(time=gcm_idx).values.astype(np.float32)
            input_first_block["input_first_block_2d"][num_2d_channels, :, :] = mask_data
        return input_first_block

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """
        Get the input and target data for a given index.

        Parameters
        ----------
        idx : int
            Index of the data to retrieve.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing the input data, target data, and associated metadata.
        """
        # ToDo: do mini-batch that come from same file?
        gcm_str, gcm_idx, crcm_idx = self.valid_idx[idx]
        xarray_dataset_gcm = self.get_open_dataset("gcm", gcm_str)
        if self.keep_3d_variables:
            input_first_block = self.input_first_block_as_3d(xarray_dataset_gcm, gcm_idx)
        else:
            input_first_block = self.input_first_block_as_2d_channels(xarray_dataset_gcm, gcm_idx)
        emission_data = {}
        for emission_name in self.emission_names:
            emission_value = xarray_dataset_gcm[emission_name][gcm_idx].values
            if self.normalize:
                emission_value = np.clip(
                    normalize(
                        emission_value,
                        valid_min=cmip6_variables[emission_name].normalize_min,
                        valid_max=cmip6_variables[emission_name].normalize_max,
                    ),
                    -1.0,
                    1.0,
                )
            emission_data[emission_name] = emission_value
        xarray_dataset_crcm = self.get_open_dataset("crcm", gcm_str)
        target = np.zeros(0)  # placeholder
        for i, variable_name in enumerate(self.crcm_variables):
            xarray_variable = xarray_dataset_crcm[variable_name]
            if target.size == 0:
                target = np.zeros(
                    (len(self.crcm_variables), xarray_variable.shape[1], xarray_variable.shape[2]), dtype=np.float32
                )
            crcm_data = xarray_variable.isel(time=crcm_idx).values
            mode = self.target_normalization.get(variable_name)
            if self.normalize and is_unit_only_normalization(mode):
                crcm_data = to_target_units(crcm_data, str(mode))
            elif self.normalize:
                crcm_data = normalize(
                    crcm_data,
                    valid_min=crcm_variables[variable_name].normalize_min,
                    valid_max=crcm_variables[variable_name].normalize_max,
                    log_normalize=crcm_variables[variable_name].log_normalize,
                    log_offset=crcm_variables[variable_name].normalize_log_offset,
                )
            target[i, :, :] = crcm_data

        current_datetime = xarray_dataset_crcm.indexes["time"][crcm_idx]

        return {
            **input_first_block,
            "target": target,
            "simulation": gcm_str,
            "year": np.array(current_datetime.year),
            "month": np.array(current_datetime.month),
            "day": np.array(current_datetime.day),
            **emission_data,
        }
