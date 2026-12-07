from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray
from torch.utils import data as td

from resoterre.data_management.cftime_utils import dates_in_range
from resoterre.hybrid_data_loaders.crcm_emulator_data_loader import CRCMEmulatorDataset


def _write_mock_zarr_pair(
    gcm_dir: Path,
    crcm_dir: Path,
    simulation: list[str],
    n_days: int = 4,
    fill_value: float = 280.0,
) -> str:
    sim_key = f"{simulation[0]}_{simulation[1]}_{simulation[2]}"
    time_data = dates_in_range(datetime(2000, 1, 1), datetime(2000, 1, n_days), calendar="standard", freq="D")
    time_encoding = {"units": "days since 1850-01-01", "calendar": "standard"}

    gcm_ds = xarray.Dataset(
        data_vars={
            "tas": (("time", "rlat", "rlon"), np.full((n_days, 4, 4), fill_value, dtype=np.float32)),
            "CO2": (("time",), np.full((n_days,), 370.0, dtype=np.float32)),
        },
        coords={
            "time": time_data.values,
            "variable_names": (("num_variables",), np.array(["tas"], dtype=str)),
            "is_computed": (("num_variables", "time"), np.ones((1, n_days), dtype=np.int8)),
        },
    )
    gcm_ds.to_zarr(gcm_dir / f"crcm_emulator_input_{sim_key}.zarr", mode="w", encoding={"time": time_encoding})

    crcm_ds = xarray.Dataset(
        data_vars={
            "tas": (("time", "rlat", "rlon"), np.full((n_days, 8, 8), fill_value + 1.0, dtype=np.float32)),
        },
        coords={
            "time": time_data.values,
            "variable_names": (("num_variables",), np.array(["tas"], dtype=str)),
            "is_computed": (("num_variables", "time"), np.ones((1, n_days), dtype=np.int8)),
        },
    )
    crcm_ds.to_zarr(crcm_dir / f"crcm_emulator_output_{sim_key}.zarr", mode="w", encoding={"time": time_encoding})
    return sim_key


def test_init_opens_each_zarr_once_and_getitem_reuses_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gcm_dir = tmp_path / "gcm"
    crcm_dir = tmp_path / "crcm"
    gcm_dir.mkdir()
    crcm_dir.mkdir()
    sim = ["CNRM-ESM2-1", "historical", "r1i1p1f2"]
    sim_key = _write_mock_zarr_pair(gcm_dir, crcm_dir, sim, n_days=4)

    real_open = xarray.open_dataset
    open_calls: list[Path] = []
    close_calls: list[xarray.Dataset] = []
    real_close = xarray.Dataset.close

    def tracked_open(filename_or_obj: Any, *args: Any, **kwargs: Any) -> xarray.Dataset:
        open_calls.append(Path(filename_or_obj))
        return real_open(filename_or_obj, *args, **kwargs)

    def tracked_close(self: xarray.Dataset) -> None:
        close_calls.append(self)
        real_close(self)

    monkeypatch.setattr(xarray, "open_dataset", tracked_open)
    monkeypatch.setattr(xarray.Dataset, "close", tracked_close)

    dataset = CRCMEmulatorDataset(
        path_gcm_preprocessing=gcm_dir,
        path_crcm_preprocessing=crcm_dir,
        simulations=[sim],
        gcm_variables=["tas"],
        crcm_variables=["tas"],
        time_periods=[[datetime(2000, 1, 1), datetime(2000, 1, 4)]],
        emission_names=["CO2"],
        max_open_datasets=2,
    )
    try:
        # __init__ should open each Zarr store once and leave cached handles open
        assert len(open_calls) == 2
        assert len(close_calls) == 0
        assert list(dataset.gcm_open_dataset) == [sim_key]
        assert list(dataset.crcm_open_dataset) == [sim_key]
        assert len(dataset) == 4

        # Subsequent __getitem__ calls reuse the cached open datasets without reopening or closing
        for i in range(len(dataset)):
            sample = dataset[i]
            assert sample["input_first_block"].shape == (1, 4, 4)
            assert sample["target"].shape == (1, 8, 8)
            assert int(sample["day"]) == i + 1

        assert len(open_calls) == 2
        assert len(close_calls) == 0
    finally:
        dataset.close()


def test_lru_eviction_closes_least_recently_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gcm_dir = tmp_path / "gcm"
    crcm_dir = tmp_path / "crcm"
    gcm_dir.mkdir()
    crcm_dir.mkdir()
    sims = [
        ["CNRM-ESM2-1", "historical", "r1i1p1f2"],
        ["CNRM-ESM2-1", "ssp245", "r1i1p1f2"],
        ["CNRM-ESM2-1", "ssp585", "r1i1p1f2"],
    ]
    keys = [_write_mock_zarr_pair(gcm_dir, crcm_dir, sim, n_days=2) for sim in sims]

    closed_ids: list[int] = []
    real_close = xarray.Dataset.close

    def tracked_close(self: xarray.Dataset) -> None:
        closed_ids.append(id(self))
        real_close(self)

    monkeypatch.setattr(xarray.Dataset, "close", tracked_close)

    dataset = CRCMEmulatorDataset(
        path_gcm_preprocessing=gcm_dir,
        path_crcm_preprocessing=crcm_dir,
        simulations=sims,
        gcm_variables=["tas"],
        crcm_variables=["tas"],
        time_periods=[[datetime(2000, 1, 1), datetime(2000, 1, 2)]],
        emission_names=["CO2"],
        max_open_datasets=2,
    )
    try:
        # After init across 3 sims with max_open_datasets=2, keys[0] was evicted and keys[1], keys[2] remain
        assert list(dataset.gcm_open_dataset) == [keys[1], keys[2]]
        assert len(closed_ids) == 2  # keys[0] gcm + keys[0] crcm

        # Touch keys[1] so keys[2] becomes the least recently used
        ds_sim1 = dataset.get_open_dataset("gcm", keys[1])
        ds_sim2 = dataset.get_open_dataset("gcm", keys[2])
        # Refresh keys[1] again so order is [keys[2], keys[1]]
        assert dataset.get_open_dataset("gcm", keys[1]) is ds_sim1
        assert list(dataset.gcm_open_dataset) == [keys[2], keys[1]]

        # Opening keys[0] should evict and close keys[2] (LRU), keeping keys[1] and keys[0]
        closed_before = len(closed_ids)
        dataset.get_open_dataset("gcm", keys[0])
        assert list(dataset.gcm_open_dataset) == [keys[1], keys[0]]
        assert len(closed_ids) == closed_before + 1
        assert closed_ids[-1] == id(ds_sim2)
    finally:
        dataset.close()


def test_close_clears_caches_and_allows_reopen(tmp_path: Path) -> None:
    gcm_dir = tmp_path / "gcm"
    crcm_dir = tmp_path / "crcm"
    gcm_dir.mkdir()
    crcm_dir.mkdir()
    sim = ["CNRM-ESM2-1", "historical", "r1i1p1f2"]
    sim_key = _write_mock_zarr_pair(gcm_dir, crcm_dir, sim, n_days=2)

    dataset = CRCMEmulatorDataset(
        path_gcm_preprocessing=gcm_dir,
        path_crcm_preprocessing=crcm_dir,
        simulations=[sim],
        gcm_variables=["tas"],
        crcm_variables=["tas"],
        time_periods=[[datetime(2000, 1, 1), datetime(2000, 1, 2)]],
        emission_names=["CO2"],
    )
    assert sim_key in dataset.gcm_open_dataset
    assert sim_key in dataset.crcm_open_dataset

    dataset.close()
    assert dataset.gcm_open_dataset == {}
    assert dataset.crcm_open_dataset == {}

    # Accessing again cleanly reopens and populates the cache
    sample = dataset[0]
    assert sample["target"].shape == (1, 8, 8)
    assert sim_key in dataset.gcm_open_dataset
    assert sim_key in dataset.crcm_open_dataset
    dataset.close()


def test_getstate_strips_open_datasets_and_spawn_dataloader_works(tmp_path: Path) -> None:
    gcm_dir = tmp_path / "gcm"
    crcm_dir = tmp_path / "crcm"
    gcm_dir.mkdir()
    crcm_dir.mkdir()
    sim = ["CNRM-ESM2-1", "historical", "r1i1p1f2"]
    _write_mock_zarr_pair(gcm_dir, crcm_dir, sim, n_days=4)

    dataset = CRCMEmulatorDataset(
        path_gcm_preprocessing=gcm_dir,
        path_crcm_preprocessing=crcm_dir,
        simulations=[sim],
        gcm_variables=["tas"],
        crcm_variables=["tas"],
        time_periods=[[datetime(2000, 1, 1), datetime(2000, 1, 4)]],
        emission_names=["CO2"],
    )
    try:
        assert len(dataset.gcm_open_dataset) == 1
        state = dataset.__getstate__()
        assert state["gcm_open_dataset"] == {}
        assert state["crcm_open_dataset"] == {}
        # Original dataset keeps its open cache intact
        assert len(dataset.gcm_open_dataset) == 1

        loader = td.DataLoader(dataset, batch_size=2, num_workers=1, multiprocessing_context="spawn")
        batches = list(loader)
        assert len(batches) == 2
        assert batches[0]["target"].shape == (2, 1, 8, 8)
    finally:
        dataset.close()


def test_invalid_max_open_datasets_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_open_datasets must be at least 1"):
        CRCMEmulatorDataset(
            path_gcm_preprocessing=tmp_path,
            path_crcm_preprocessing=tmp_path,
            simulations=[],
            gcm_variables=["tas"],
            crcm_variables=["tas"],
            time_periods=[],
            max_open_datasets=0,
        )
