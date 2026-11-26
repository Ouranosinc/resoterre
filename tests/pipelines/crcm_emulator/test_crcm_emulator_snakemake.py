"""Tests for the crcm_emulator snakemake workflow."""

import tempfile
from pathlib import Path

import pytest
import yaml

from resoterre.snakemake_utils import run_snakemake


@pytest.mark.long
@pytest.mark.snakemake
def test_crcm_emulator_snakemake_dry_run():
    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(__file__).resolve().parents[3]
        snakemake_file = Path(root, "scripts", "meta_workflows", "crcm_emulator", "rules", "01_crcm_to_zarr.smk")
        config_file = Path(root, "configs", "crcm_emulator", "crcm_emulator_mock_pipeline.yaml")
        with Path(config_file).open() as f:
            config_dict = yaml.safe_load(f)
        config_dict["output"] = Path(tmp_dir, "output")
        config_dict["regridding_weights"] = Path(tmp_dir, "regridding_weights")
        config_dict["gcm_data"] = Path(tmp_dir, "gcm_data")
        config_dict["emission_data"] = Path(tmp_dir, "emission_data")
        config_dict["crcm_data"] = Path(tmp_dir, "crcm_data")
        config_dict["baseline_out_dirs"]["interpolation"] = Path(tmp_dir, "baselines")
        config_dict["preprocessing"]["gcm"]["path"] = Path(tmp_dir, "gcm_preprocessing")
        config_dict["preprocessing"]["crcm"]["path"] = Path(tmp_dir, "crcm_preprocessing")
        config_tmp_file = Path(tmp_dir, "config_tmp.yaml")
        with Path(config_tmp_file).open("w") as f:
            yaml.safe_dump(config_dict, f)
        result = run_snakemake(
            snakemake_file=snakemake_file,
            output_dir=Path(tmp_dir),
            num_cores=8,
            extra_args=["--config", "config_yaml=" + str(config_tmp_file), "--dry-run", "-p"],
            timeout=60,
        )
        assert result.returncode == 0
        assert Path(tmp_dir, "output.txt").is_file()


@pytest.mark.long
@pytest.mark.snakemake
def test_crcm_emulator_snakemake_full_workflow():
    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(__file__).resolve().parents[3]
        snakemake_file = Path(root, "scripts", "meta_workflows", "crcm_emulator", "rules", "01_crcm_to_zarr.smk")
        config_file = Path(root, "configs", "crcm_emulator", "crcm_emulator_mock_pipeline.yaml")
        result = run_snakemake(
            snakemake_file=snakemake_file,
            output_dir=Path(tmp_dir),
            num_cores=8,
            extra_args=["--config", "config_yaml=" + str(config_file), "--rerun-incomplete", "--reason"],
            timeout=60,
        )
        assert result.returncode == 0
        assert Path(tmp_dir, "output.txt").is_file()
