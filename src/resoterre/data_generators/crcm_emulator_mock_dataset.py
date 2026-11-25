"""Module for generating mock CRCM emulator data."""

import logging
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import xarray
from torch.utils import data as td

from resoterre.config.data import DEFAULT_EMISSION_NAMES
from resoterre.datasets.cmip6.cmip6_utils import gcm_calendars
from resoterre.datasets.crcm.crcm_utils import crcm_north_america_grid_coordinates
from resoterre.hybrid_data_loaders.crcm_emulator_data_loader import NUM_DATE_LINEAR_INPUTS
from resoterre.pipelines.crcm_emulator.crcm_emulator_zarr import (
    crcm_emulator_input_format,
    crcm_emulator_output_format,
)


logger = logging.getLogger(__name__)


def mock_gcm_data(path_output: Path | str, allow_overwrite: bool = False) -> None:
    """
    Generate mock GCM data for the CRCM emulator.

    Parameters
    ----------
    path_output : Path | str
        Path to the output directory where mock data will be stored.
    allow_overwrite : bool, optional
        Whether to allow overwriting existing files, by default False.
    """
    Path(path_output, "CNRM-ESM2-1").mkdir(parents=True, exist_ok=True)
    # Currently only generating CNRM-ESM2-1 mock data
    nc_file = Path(path_output, "CNRM-ESM2-1", "tas_day_CNRM-ESM2-1_historical_r1i1p1f2_gr_18500101-20141231.nc")
    if allow_overwrite or not nc_file.is_file():
        # If GCMs with other calendars are required, move time logic to cftime_utils.py
        start_datetime = datetime(1850, 1, 1, 12)
        delta_t = timedelta(days=1)
        num_days = (datetime(2015, 1, 1, 12) - start_datetime).days
        times = [start_datetime + i * delta_t for i in range(num_days)]
        ds = xarray.Dataset(
            {
                "tas": (("time", "lat", "lon"), np.zeros((num_days, 128, 256), dtype="float32")),
            },
            coords={
                "time": times,
                "lat": np.linspace(-88.927735, 88.927735, 128),
                "lon": np.linspace(0, 358.59375, 256),
            },
        )
        ds.to_netcdf(
            nc_file,
            engine="h5netcdf",
            encoding={
                "tas": {
                    "zlib": True,
                    "complevel": 1,
                    "shuffle": False,
                    "dtype": "float32",
                    "chunksizes": (16, 128, 256),
                }
            },
        )
    nc_file = Path(path_output, "CNRM-ESM2-1", "tas_day_CNRM-ESM2-1_ssp245_r1i1p1f2_gr_20150101-21001231.nc")
    if allow_overwrite or not nc_file.is_file():
        start_datetime = datetime(2015, 1, 1, 12)
        delta_t = timedelta(days=1)
        times = [start_datetime + i * delta_t for i in range(31411)]
        ds = xarray.Dataset(
            {
                "tas": (("time", "lat", "lon"), np.zeros((31411, 128, 256), dtype="float32")),
            },
            coords={
                "time": times,
                "lat": np.linspace(-88.927735, 88.927735, 128),
                "lon": np.linspace(0, 358.59375, 256),
            },
        )
        ds.to_netcdf(
            nc_file,
            engine="h5netcdf",
            encoding={
                "tas": {
                    "zlib": True,
                    "complevel": 1,
                    "shuffle": False,
                    "dtype": "float32",
                    "chunksizes": (16, 128, 256),
                }
            },
        )


def mock_emissions(path_output: Path | str, allow_overwrite: bool = False) -> None:
    """
    Generate mock emissions data for the CRCM emulator.

    Parameters
    ----------
    path_output : Path | str
        Path to the output directory where mock emissions data will be stored.
    allow_overwrite : bool, optional
        Whether to allow overwriting existing files, by default False.
    """
    Path(path_output).mkdir(parents=True, exist_ok=True)
    path_ghg = Path(path_output, "greenhouse_gases_hist3.dat")
    if allow_overwrite or not path_ghg.is_file():
        historical_ghg = "A\nB\nC\nD\nE\nF\n"
        for year in range(1750, 2026):
            historical_ghg += f"{year} 0.0 0.0 0.0 0.0 0.0 0.0\n"
        path_ghg.write_text(historical_ghg)
    for ssp in ["126", "245", "370", "585"]:
        path_ssp = Path(path_output, f"GHG_SSP{ssp}.dat")
        if not allow_overwrite and path_ssp.is_file():
            continue
        ssp_ghg = "A\nB\nC\nD\nE\nF\n"
        for year in range(2015, 2501):
            ssp_ghg += f"{year} 0.0 0.0 0.0 0.0 0.0 0.0\n"
        path_ssp.write_text(ssp_ghg)


def mock_crcm_data(
    path_output: Path | str,
    allow_overwrite: bool = False,
    earliest_archive_start_year: int = 2001,
    latest_archive_start_year: int = 2021,
) -> None:
    """
    Generate mock CRCM data for the CRCM emulator.

    Parameters
    ----------
    path_output : Path | str
        Path to the output directory where mock data will be stored.
    allow_overwrite : bool, optional
        Whether to allow overwriting existing files, by default False.
    earliest_archive_start_year : int
        The earliest starting year for the mock data.
    latest_archive_start_year : int
        The latest starting year for the mock data.
    """
    archive_start_years = list(range(1951, 2012, 5)) + [2015] + list(range(2016, 2097, 5))
    if earliest_archive_start_year not in archive_start_years or latest_archive_start_year not in archive_start_years:
        raise ValueError(f"Invalid archive start years: {earliest_archive_start_year}, {latest_archive_start_year}")
    rlon, rlat, lon, lat = crcm_north_america_grid_coordinates()
    for scenario in ["historical", "ssp245"]:
        if scenario == "historical":
            years = list(range(earliest_archive_start_year, min(latest_archive_start_year, 2012), 5))
            version = "v2-r1"
        else:
            years = []
            if earliest_archive_start_year <= 2015:
                years = [2015]
            years += list(range(max(2016, earliest_archive_start_year), latest_archive_start_year + 1, 5))
            version = "v1-r1"
        path_data = Path(
            path_output, "CNRM-ESM2-1", scenario, "r1i1p1f2", "CRCM5-SN", version, "day", "tas", "v20260508"
        )
        path_data.mkdir(parents=True, exist_ok=True)
        # Currently only generating CNRM-ESM2-1 mock data
        for year in years:
            final_year = year + 4
            if year == 2011:
                final_year = 2014
            elif year == 2015:
                final_year = 2015
            nc_file = Path(
                path_data,
                f"tas_NAM-12_CNRM-ESM2-1_{scenario}_r1i1p1f2_OURANOS_CRCM5-SN_{version}_day_{year}0101-{final_year}1231.nc",
            )
            if allow_overwrite or not nc_file.is_file():
                # If GCMs with other calendars are required, move time logic to cftime_utils.py
                current_datetime = datetime(year, 1, 1, 12)
                times = []
                while current_datetime.year <= final_year:
                    times.append(current_datetime)
                    current_datetime += timedelta(days=1)
                ds = xarray.Dataset(
                    {
                        "tas": (("time", "rlat", "rlon"), np.zeros((len(times), 628, 655), dtype="float32")),
                    },
                    coords={
                        "time": times,
                        "rlat": rlat,
                        "rlon": rlon,
                        "lat": (("rlat", "rlon"), lat),
                        "lon": (("rlat", "rlon"), lon),
                    },
                )
                ds.to_netcdf(
                    nc_file,
                    engine="h5netcdf",
                    encoding={
                        "time": {"units": "days since 1950-01-01", "dtype": "float64"},
                        "tas": {
                            "zlib": True,
                            "complevel": 1,
                            "shuffle": False,
                            "dtype": "float32",
                            "chunksizes": (8, 628, 655),
                        },
                    },
                )


def mock_gcm_preprocessing_data(path_output: Path, allow_overwrite: bool = False) -> None:
    """
    Mock GCM preprocessing data.

    Parameters
    ----------
    path_output : Path
        Path to the output directory.
    allow_overwrite : bool
        Whether to allow overwriting existing data, by default False.
    """
    path_output.mkdir(parents=True, exist_ok=True)
    mock_emissions(path_output, allow_overwrite=allow_overwrite)
    zarr_path = Path(path_output, "crcm_emulator_input_CNRM-ESM2-1_historical_r1i1p1f2.zarr")
    if allow_overwrite and zarr_path.is_dir():
        shutil.rmtree(zarr_path)
    elif not allow_overwrite and zarr_path.is_dir():
        return
    crcm_emulator_input_format(
        path_output=zarr_path,
        start_datetime=datetime(1951, 1, 1),
        end_datetime=datetime(2100, 12, 31),
        expected_variables=["ta", "tas"],
        institution="unknown",
        tile_size=608,
        coarsen_factor=8,
        calendar=gcm_calendars["CNRM-ESM2-1"],
        path_emissions=[Path(path_output, "greenhouse_gases_hist3.dat"), Path(path_output, "GHG_SSP245.dat")],
        chunk_size=8,
    )
    # ToDo: fill with some dummy data.


def mock_crcm_preprocessing_data(path_output: Path, allow_overwrite: bool = False) -> None:
    """
    Mock CRCM preprocessing data.

    Parameters
    ----------
    path_output : Path
        Path to the output directory.
    allow_overwrite : bool
        Whether to allow overwriting existing data, by default False.
    """
    path_output.mkdir(parents=True, exist_ok=True)
    zarr_path = Path(path_output, "crcm_emulator_output_CNRM-ESM2-1_historical_r1i1p1f2.zarr")
    if allow_overwrite and zarr_path.is_dir():
        shutil.rmtree(zarr_path)
    elif not allow_overwrite and zarr_path.is_dir():
        return
    crcm_emulator_output_format(
        path_output=zarr_path,
        start_datetime=datetime(1951, 1, 1),
        end_datetime=datetime(2100, 12, 31),
        expected_variables=["tas"],
        institution="unknown",
        tile_size=576,
        calendar=gcm_calendars["CNRM-ESM2-1"],
        chunk_size=8,
    )
    # ToDo: fill with some dummy data.


class CRCMEmulatorMockDataset(td.Dataset):  # type: ignore[misc]
    """
    Dataset for the CRCM emulator, mock data.

    Parameters
    ----------
    num_samples : int
        Number of samples in the dataset.
    num_input_channels : int
        Number of input channels.
    num_output_channels : int
        Number of output channels.
    tile_size : int
        Size of the output tile.
    coarsen_factor : int
        Factor by which the input data is coarsened.
    emission_names : list[str], optional
        Names of the greenhouse gas forcings, ``DEFAULT_EMISSION_NAMES`` if not provided.
    """

    def __init__(
        self,
        num_samples: int,
        num_input_channels: int = 2,
        num_output_channels: int = 2,
        tile_size: int = 608,
        coarsen_factor: int = 8,
        emission_names: list[str] | None = None,
    ) -> None:
        self.num_samples = num_samples
        self.num_input_channels = num_input_channels
        self.num_output_channels = num_output_channels
        self.emission_names = list(DEFAULT_EMISSION_NAMES if emission_names is None else emission_names)
        self.num_linear_inputs = NUM_DATE_LINEAR_INPUTS + len(self.emission_names)
        self.tile_size = tile_size
        self.coarsen_factor = coarsen_factor
        self.coarse_size = tile_size // coarsen_factor

    def __len__(self) -> int:
        """
        Get the number of sample in the dataset.

        Returns
        -------
        int
            Number of samples in the dataset.
        """
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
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
        emission_data = {name: np.array(1.0, dtype=np.float32) for name in self.emission_names}

        return {
            "input_first_block": np.random.rand(self.num_input_channels, self.coarse_size, self.coarse_size).astype(
                np.float32
            ),
            "target": np.random.rand(self.num_output_channels, self.tile_size, self.tile_size).astype(np.float32),
            "year": np.array(2024, dtype=np.float32),
            "month": np.array(6, dtype=np.float32),
            "day": np.array(6, dtype=np.float32),
            **emission_data,
        }
