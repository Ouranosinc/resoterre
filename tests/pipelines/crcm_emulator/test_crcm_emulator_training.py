import json
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import xarray
from torch.utils import data as td

from resoterre.config import (
    BaseMetricConfig,
    BasePlotConfig,
    CRCMEmulatorConfig,
    CRCMEmulatorDataConfig,
    CRCMEmulatorInferenceConfig,
    CRCMEmulatorLossConfig,
    CRCMEmulatorModelConfig,
    CRCMEmulatorPathsConfig,
    CRCMEmulatorPreprocessingConfig,
    CRCMEmulatorSourcePreprocessingConfig,
    CRCMEmulatorTrainingConfig,
    ExperimentLoggerConfig,
    OptimizerConfig,
)
from resoterre.config.metrics import (
    MeanBiasConfig,
    RMSEConfig,
    SpatialPowerSpectrumConfig,
    SpatioTemporalDistributionConfig,
    TemporalPowerSpectrumConfig,
    TemporalQuantileBiasConfig,
    TemporalQuantileBiasMapConfig,
)
from resoterre.config.metrics_climate import DaysAboveThresholdConfig
from resoterre.data_generators.crcm_emulator_mock_dataset import CRCMEmulatorMockDataset
from resoterre.data_management.data_io import SampleReservoir
from resoterre.data_management.timeseries import MultiTimeseries
from resoterre.datasets.crcm.crcm_variables import crcm_variables
from resoterre.logging_utils import start_root_logger
from resoterre.ml.network_manager import NeuralNetworksManager
from resoterre.ml.neural_networks_unet import UNet
from resoterre.pipelines.crcm_emulator import crcm_emulator_training
from resoterre.pipelines.crcm_emulator.crcm_emulator_zarr import PredictionZarrWriter
from resoterre.pipelines.crcm_emulator.diagnostics_output import save_diagnostics
from resoterre.pipelines.crcm_emulator.losses import AsymmetricMAELoss
from resoterre.pipelines.crcm_emulator.metrics import RunningMetrics, denormalize_crcm, radial_power_spectrum


def test_crcm_emulator_training():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
            optimizer=OptimizerConfig(lr=1e-3, weight_decay=1e-5),
            loss=CRCMEmulatorLossConfig(),
        )
        _ = start_root_logger(basic_config_args={"filename": Path(tmp_dir, "training.log")})
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)

        # Bypassing data loader from zarr files
        if config.data.coarsen_factor is None:
            raise ValueError("coarsen_factor must be specified in the configuration.")
        runner.dataset = CRCMEmulatorMockDataset(
            num_samples=64,
            num_input_channels=2,
            num_output_channels=2,
            tile_size=config.data.tile_size,
            coarsen_factor=config.data.coarsen_factor,
        )
        runner.train_data_loader = td.DataLoader(runner.dataset, runner.config.data.batch_size, shuffle=True)
        validation_dataset = CRCMEmulatorMockDataset(
            num_samples=16,
            num_input_channels=2,
            num_output_channels=2,
            tile_size=config.data.tile_size,
            coarsen_factor=config.data.coarsen_factor,
        )
        runner.validation_data_loaders = {
            "val": td.DataLoader(validation_dataset, runner.config.data.batch_size, shuffle=False)
        }
        runner.validation_data_loader = runner.validation_data_loaders["val"]
        runner.init_unet()

        runner(epoch=1, device=runner.config.training.device)
        if config.paths.output is None:
            raise ValueError("path_output must be specified in the configuration.")
        assert Path(config.paths.output, "training.log").is_file()
        assert Path(config.paths.output, "test_epoch_001_latest.pth").is_file()
        assert Path(config.paths.output, "test_epoch_001_best.pth").is_file()
        results = json.loads(Path(config.paths.output, "test_training_results.json").read_text())
        assert "LastVal loss" in results
        assert "LastVal loss_val" in results
        assert results["BestVal loss_val"] == results["LastVal loss_val"]  # a single epoch is the best epoch
        assert "LastVal mae_loss_val" in results
        assert not list(Path(config.paths.output).glob("training_visualization_*.png"))


def test_crcm_emulator_training_with_non_tensor_batch_metrics():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(
                tile_size=128,
                coarsen_factor=4,
                batch_size=4,
                crcm_variables=["tas", "pr"],
                training_periods={"historical": ("2000-01-01", "2010-12-31")},
            ),
            model=CRCMEmulatorModelConfig(kernel_size=3, initial_num_of_hidden_channels=8, depth=2),
            optimizer=OptimizerConfig(lr=1e-3, weight_decay=1e-5),
            loss=CRCMEmulatorLossConfig(),
            training=CRCMEmulatorTrainingConfig(
                nb_of_epochs=2,
                device="cpu",
                validation_metrics=[TemporalQuantileBiasConfig(variables=["tas"], reservoir_size=1000, quantile=0.95)],
            ),
        )
        _ = start_root_logger(basic_config_args={"filename": Path(tmp_dir, "training.log")})
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)

        # Bypassing data loader from zarr files
        if config.data.coarsen_factor is None:
            raise ValueError("coarsen_factor must be specified in the configuration.")
        runner.dataset = CRCMEmulatorMockDataset(
            num_samples=64,
            num_input_channels=2,
            num_output_channels=2,
            tile_size=config.data.tile_size,
            coarsen_factor=config.data.coarsen_factor,
        )
        runner.train_data_loader = td.DataLoader(runner.dataset, runner.config.data.batch_size, shuffle=True)
        validation_dataset = CRCMEmulatorMockDataset(
            num_samples=16,
            num_input_channels=2,
            num_output_channels=2,
            tile_size=config.data.tile_size,
            coarsen_factor=config.data.coarsen_factor,
        )
        runner.validation_data_loaders = {
            "historical": td.DataLoader(validation_dataset, runner.config.data.batch_size, shuffle=False)
        }
        runner.validation_data_loader = runner.validation_data_loaders["historical"]
        runner.init_unet()

        runner(epoch=1, device=runner.config.training.device)
        if config.paths.output is None:
            raise ValueError("path_output must be specified in the configuration.")
        assert Path(config.paths.output, "training.log").is_file()
        assert Path(config.paths.output, "test_epoch_001_latest.pth").is_file()
        assert Path(config.paths.output, "test_epoch_001_best.pth").is_file()
        results = json.loads(Path(config.paths.output, "test_training_results.json").read_text())
        assert "BestVal tas/temporal_quantile_bias_reservoir_size_1000_quantile_0p95_historical" in results
        assert "BestVal pr/temporal_quantile_bias_reservoir_size_1000_quantile_0p95_historical" not in results


def test_crcm_emulator_training_resume():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
            optimizer=OptimizerConfig(lr=1e-3, weight_decay=1e-5),
            loss=CRCMEmulatorLossConfig(),
            training=CRCMEmulatorTrainingConfig(nb_of_epochs=2, device="cpu"),
        )

        def make_runner() -> crcm_emulator_training.CRCMEmulatorTrainingFromConfig:
            runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
            mock_kwargs: dict[str, Any] = {
                "num_input_channels": 2,
                "num_output_channels": 2,
                "tile_size": 128,
                "coarsen_factor": 4,
            }
            runner.dataset = CRCMEmulatorMockDataset(num_samples=8, **mock_kwargs)
            runner.train_data_loader = td.DataLoader(runner.dataset, 4, shuffle=True)
            validation_dataset = CRCMEmulatorMockDataset(num_samples=4, **mock_kwargs)
            runner.validation_data_loaders = {"val": td.DataLoader(validation_dataset, 4, shuffle=False)}
            runner.validation_data_loader = runner.validation_data_loaders["val"]
            runner.init_unet()
            return runner

        first_runner = make_runner()
        first_runner(epoch=1, device="cpu")
        assert Path(tmp_dir, "test_epoch_001_latest.pth").is_file()

        resumed_runner = make_runner()
        resumed_runner.load_state(Path(tmp_dir), tag="latest")
        assert resumed_runner.epoch_counter == 1
        resumed_runner.training_loop()
        assert resumed_runner.epoch_counter == 2
        assert Path(tmp_dir, "test_epoch_002_latest.pth").is_file()
        assert not Path(tmp_dir, "test_epoch_001_latest.pth").exists()


def test_crcm_emulator_training_figures_logged_to_comet_only():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        runner.experiment_logger.experiment = MagicMock()
        data = torch.zeros(1, 2, 8, 8)
        for iteration in (99, 100, 101, 200):
            runner.total_iterations = iteration
            runner.output_training_figures(data, data, data)
        steps = [call.kwargs["step"] for call in runner.experiment_logger.experiment.log_figure.call_args_list]
        assert steps == [100, 200]
        assert not list(Path(tmp_dir).glob("*.png"))


def test_crcm_emulator_training_figure_frequency_is_configurable():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
        )
        data = torch.zeros(1, 2, 8, 8)
        for figure_every_n_steps, expected_steps in ((5, [5, 10]), (0, [])):
            training_config = CRCMEmulatorTrainingConfig(figure_every_n_steps=figure_every_n_steps)
            runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(
                config=config.model_copy(update={"training": training_config})
            )
            runner.experiment_logger.experiment = MagicMock()
            for iteration in range(1, 11):
                runner.total_iterations = iteration
                runner.output_training_figures(data, data, data)
            log_figure = runner.experiment_logger.experiment.log_figure
            assert [call.kwargs["step"] for call in log_figure.call_args_list] == expected_steps


def test_crcm_emulator_test_evaluation_reports_test_metrics():
    # same flow as scripts/crcm_emulator/04_inference.py: load a checkpoint, evaluate, consolidate
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
            loss=CRCMEmulatorLossConfig(),
            training=CRCMEmulatorTrainingConfig(nb_of_epochs=1, device="cpu"),
        )
        mock_kwargs: dict[str, Any] = {
            "num_input_channels": 2,
            "num_output_channels": 2,
            "tile_size": 128,
            "coarsen_factor": 4,
        }

        def make_runner(training: CRCMEmulatorTrainingConfig) -> crcm_emulator_training.CRCMEmulatorTrainingFromConfig:
            runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(
                config=config.model_copy(update={"training": training})
            )
            runner.dataset = CRCMEmulatorMockDataset(num_samples=8, **mock_kwargs)
            runner.train_data_loader = td.DataLoader(runner.dataset, 4, shuffle=True)
            validation_dataset = CRCMEmulatorMockDataset(num_samples=4, **mock_kwargs)
            runner.validation_data_loaders = {"val": td.DataLoader(validation_dataset, 4, shuffle=False)}
            runner.validation_data_loader = runner.validation_data_loaders["val"]
            runner.init_unet()
            return runner

        make_runner(config.training)(epoch=1, device="cpu")

        # a batch of 4 and a partial batch of 1
        test_data_loader = td.DataLoader(CRCMEmulatorMockDataset(num_samples=5, **mock_kwargs), 4, shuffle=False)
        for metric_configs, expected in (
            (
                [MeanBiasConfig(variables=["tas", "pr"])],
                {"loss", "mae_loss", "tas/mae_loss", "pr/mae_loss", "tas/mean_bias", "pr/mean_bias"},
            ),
            ([], {"loss", "mae_loss", "tas/mae_loss", "pr/mae_loss"}),
        ):
            runner = make_runner(config.training)
            runner.config = runner.config.model_copy(
                update={"inference": runner.config.inference.model_copy(update={"evaluation_metrics": metric_configs})}
            )
            runner.load_state(Path(tmp_dir), tag="latest")
            results = runner.evaluate(test_data_loader)
            # float and int are used to identify scalar metrics
            assert all(isinstance(v, (int, float)) for v in results.values())
            assert set(results) == expected
            assert runner.running_validation_metrics.running_metrics == {}
            assert len(runner.validation_metrics) == 0


def test_crcm_emulator_training_lr_scheduler_and_early_stopping(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
            optimizer=OptimizerConfig(lr=1e-3),
            training=CRCMEmulatorTrainingConfig(
                nb_of_epochs=4, device="cpu", lr_scheduler=True, lr_warmup_steps=1, early_stopping_patience=1
            ),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        mock_kwargs: dict[str, Any] = {
            "num_input_channels": 2,
            "num_output_channels": 2,
            "tile_size": 128,
            "coarsen_factor": 4,
        }
        runner.dataset = CRCMEmulatorMockDataset(num_samples=8, **mock_kwargs)
        runner.train_data_loader = td.DataLoader(runner.dataset, 4, shuffle=True)
        validation_dataset = CRCMEmulatorMockDataset(num_samples=4, **mock_kwargs)
        runner.validation_data_loaders = {"val": td.DataLoader(validation_dataset, 4, shuffle=False)}
        runner.validation_data_loader = runner.validation_data_loaders["val"]
        runner.init_unet()
        runner.experiment_logger.experiment = MagicMock()
        assert runner.patience == 1
        assert set(runner.lr_schedulers) == {"UNet"}
        optimizer = runner.optimizers["UNet"]
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3 * 1e-3)  # start of the warm-up

        monkeypatch.setattr(runner, "is_validation_improvement", lambda: False)
        runner.training_loop()
        assert runner.early_stopping_triggered
        assert runner.epoch_counter == 1  # stopped long before nb_of_epochs
        # 2 steps in epoch 1: step 1 at warm-up start, step 2 at peak lr, then cosine decay has begun
        logged_lrs = [
            call.args[0]["training_learning_rate"]
            for call in runner.experiment_logger.experiment.log_metrics.call_args_list
            if "training_learning_rate" in call.args[0]
        ]
        assert logged_lrs == pytest.approx([1e-3 * 1e-3, 1e-3])
        assert optimizer.param_groups[0]["lr"] < 1e-3


def test_crcm_emulator_training_shuffling_depends_on_seed_and_epoch_only():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
            training=CRCMEmulatorTrainingConfig(seed=7),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        runner.dataset = CRCMEmulatorMockDataset(num_samples=16, tile_size=128, coarsen_factor=4)
        loader = runner.build_data_loader(runner.dataset, shuffle=True)
        generator = runner.train_generator
        assert generator is not None
        seed = 7

        def epoch_order(epoch: int) -> list[int]:
            generator.manual_seed(seed + epoch)
            return list(iter(loader._index_sampler.sampler))

        assert epoch_order(1) == epoch_order(1)
        assert epoch_order(1) != epoch_order(2)


def _two_variable_runner(tmp_dir: str, loss: CRCMEmulatorLossConfig) -> Any:
    config = CRCMEmulatorConfig(
        experiment_name="test",
        paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
        preprocessing=CRCMEmulatorPreprocessingConfig(
            gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
            crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
        ),
        data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
        model=CRCMEmulatorModelConfig(kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None),
        loss=loss,
    )
    return crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)


def test_crcm_emulator_loss_is_the_weighted_sum_over_variables_and_terms():
    target = torch.zeros(2, 2, 16, 16)
    output = torch.stack([torch.ones(2, 16, 16), 3 * torch.ones(2, 16, 16)], dim=1)  # absolute errors: tas 1, pr 3
    with tempfile.TemporaryDirectory() as tmp_dir:
        default = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())
        loss, metrics = default.training_loss_computation(target, output)
        assert loss.item() == pytest.approx(2.0)
        assert metrics["tas/mae_loss"].item() == pytest.approx(1.0)
        assert metrics["pr/mae_loss"].item() == pytest.approx(3.0)
        assert metrics["mae_loss"].item() == pytest.approx(loss.item())

        # a larger weight makes a variable count more
        weighted = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(variables={"pr": {"mae": 3.0}}))
        loss, metrics = weighted.training_loss_computation(target, output)
        assert loss.item() == pytest.approx((1 * 1 + 3 * 3) / 4)
        assert metrics["pr/mae_loss"].item() == pytest.approx(3.0)

        # a variable whose weights are all 0 is left out
        excluded = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(variables={"tas": {"mae": 0.0}}))
        loss, metrics = excluded.training_loss_computation(target, output)
        assert loss.item() == pytest.approx(3.0)
        assert "tas/mae_loss" not in metrics

        # only the ratios between weights matter
        scaled = _two_variable_runner(
            tmp_dir, CRCMEmulatorLossConfig(variables={"tas": {"mse": 2.0}, "pr": {"mse": 0.5}})
        )
        assert scaled.training_loss_computation(target, output)[0].item() == pytest.approx((2 * 1 + 0.5 * 9) / 2.5)


def test_crcm_emulator_variables_use_a_different_loss_per_variable():
    output = torch.zeros(2, 2, 16, 16)
    target = torch.stack([torch.full((2, 16, 16), 2.0), torch.full((2, 16, 16), 3.0)], dim=1)
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(variables={"pr": {"mse": 1.0}}))
        loss, metrics = runner.training_loss_computation(output, target)
        assert loss.item() == pytest.approx((2.0 + 9.0) / 2)  # tas uses default (mae), pr uses mse, equal weights
        assert metrics["tas/mae_loss"].item() == pytest.approx(2.0)
        assert metrics["pr/mse_loss"].item() == pytest.approx(9.0)
        assert "pr/mae_loss" not in metrics
        assert metrics["mse_loss"].item() + metrics["mae_loss"].item() == pytest.approx(loss.item())


def test_crcm_emulator_loss_terms_combine_and_are_validated():
    target = torch.rand(2, 2, 192, 192)
    output = torch.rand(2, 2, 192, 192)
    with tempfile.TemporaryDirectory() as tmp_dir:
        mse_only = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(default={"mse": 1.0}))
        both = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(default={"mse": 2.0, "ssim": 0.5}))
        mse_loss = mse_only.training_loss_computation(target, output)[0]
        loss, metrics = both.training_loss_computation(target, output)
        # weights per variable: mse 2.0 and ssim 0.5, so the total weight is 2 * (2.0 + 0.5)
        assert metrics["mse_loss"].item() == pytest.approx(mse_loss.item() * 4.0 / 5.0, rel=1e-5)
        assert loss.item() == pytest.approx(metrics["mse_loss"].item() + metrics["ssim_loss"].item(), rel=1e-5)
        assert {"tas/ssim_loss", "pr/ssim_loss"} <= set(metrics)

        with pytest.raises(ValueError, match="not in data.crcm_variables"):
            _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(variables={"uas": {"mse": 1.0}}))
        with pytest.raises(ValueError, match="Unknown losses"):
            _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(default={"bad": 1.0}))
        with pytest.raises(ValueError, match="Unknown losses"):
            _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(variables={"pr": {"huber": 1.0}}))
        with pytest.raises(ValueError, match="positive weight"):
            _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig(default={"mse": 0.0}))
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        CRCMEmulatorLossConfig(default={"mse": -1.0})


def test_crcm_emulator_training_seed():
    with tempfile.TemporaryDirectory() as tmp_dir:

        def initial_weights(seed: int | None) -> list[torch.Tensor]:
            config = CRCMEmulatorConfig(
                experiment_name="test",
                paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
                preprocessing=CRCMEmulatorPreprocessingConfig(
                    gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                    crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
                ),
                data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas"]),
                model=CRCMEmulatorModelConfig(
                    kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
                ),
                training=CRCMEmulatorTrainingConfig(seed=seed),
            )
            runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
            return [p.detach().clone() for p in runner.models["UNet"].parameters()]

        same = [torch.equal(a, b) for a, b in zip(initial_weights(1), initial_weights(1), strict=True)]
        assert all(same)
        assert not all(torch.equal(a, b) for a, b in zip(initial_weights(1), initial_weights(2), strict=True))


def test_crcm_emulator_build_test_data_loader_requires_test_periods():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        with pytest.raises(ValueError, match="test_periods"):
            runner.build_test_data_loaders()


def test_crcm_emulator_validation_figure_logged_to_comet_only():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
            optimizer=OptimizerConfig(lr=1e-3, weight_decay=1e-5),
            loss=CRCMEmulatorLossConfig(),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        runner.experiment_logger.experiment = MagicMock()
        mock_kwargs: dict[str, Any] = {
            "num_input_channels": 2,
            "num_output_channels": 2,
            "tile_size": 128,
            "coarsen_factor": 4,
        }
        runner.dataset = CRCMEmulatorMockDataset(num_samples=8, **mock_kwargs)
        validation_dataset = CRCMEmulatorMockDataset(num_samples=8, **mock_kwargs)
        runner.validation_data_loaders = {"val": td.DataLoader(validation_dataset, 4, shuffle=False)}
        runner.validation_data_loader = runner.validation_data_loaders["val"]
        runner.init_unet()
        runner.total_iterations = 7
        runner.to_device("cpu")
        runner.metrics.add_concurrent_values(0, {"loss": 1.0})
        with torch.no_grad():
            runner.validation_loop(epoch=1)
        log_figure = runner.experiment_logger.experiment.log_figure
        assert log_figure.call_count == 1
        assert log_figure.call_args.kwargs["figure_name"] == "validation_visualization"
        assert log_figure.call_args.kwargs["step"] == 7
        assert not list(Path(tmp_dir).glob("*.png"))


def test_crcm_emulator_figure_channel_names_exclude_mask():
    runner = SimpleNamespace(
        config=SimpleNamespace(data=SimpleNamespace(gcm_variables=["zg850", "psl"], crcm_variables=["tas"])),
        dataset=SimpleNamespace(num_input_channels=3),
    )
    names = crcm_emulator_training.CRCMEmulatorTrainingFromConfig.figure_channel_names(runner)  # type: ignore[arg-type]
    assert names["input_names"] == ["zg850", "psl"]
    assert names["target_names"] == ["tas"]


def test_crcm_emulator_consolidation_weights_losses_by_batch_size():
    runner = SimpleNamespace(
        config=SimpleNamespace(data=SimpleNamespace(crcm_variables=["tas"])),
        running_validation_metrics=RunningMetrics(),
        validation_metrics=MultiTimeseries(),
        validation_diagnostics={},
        validation_data_loaders={},
        metric_config_mapping={},
    )
    consolidator = crcm_emulator_training.CRCMEmulatorTrainingFromConfig
    # 128 samples with zero error, then a partial batch of 1 sample with a squared error of 100
    for batch_size, value in ((128, 0.0), (1, 100.0)):
        metrics = {"mse_loss": torch.tensor(value), "some_other_metric": torch.tensor(value)}
        consolidator.running_consolidation(runner, metrics, {}, batch_size)  # type: ignore[arg-type]
    consolidator.consolidation(runner)  # type: ignore[arg-type]
    assert runner.running_validation_metrics.running_metrics == {}
    assert runner.validation_metrics["mse_loss"].values == [pytest.approx(100 / 129)]
    # metrics that are not sample-averaged losses are a plain mean over batches
    assert runner.validation_metrics["some_other_metric"].values == [pytest.approx(50.0)]


def test_crcm_emulator_metrics_use_denormalized_data_but_losses_do_not():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
            training=CRCMEmulatorTrainingConfig(device="cpu"),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        dataset = CRCMEmulatorMockDataset(
            num_samples=2, num_input_channels=2, num_output_channels=1, tile_size=128, coarsen_factor=4
        )
        runner.dataset = dataset
        runner.init_unet()
        seen: dict[str, torch.Tensor] = {}

        class RecordMetric:
            allow_per_batch_evaluation = True

            def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
                seen["target"] = target_data
                return target_data.amax(dim=(0, 2, 3))

        class RecordMetricConfig(BaseMetricConfig):
            name: Literal["record"] = "record"

        runner.evaluation_step(
            next(iter(td.DataLoader(dataset, 2))),
            custom_metrics=[{"config": RecordMetricConfig(), "function": RecordMetric()}],
        )
        tas = crcm_variables["tas"]
        assert tas.normalize_min is not None and tas.normalize_max is not None
        assert seen["target"].min() >= tas.normalize_min
        assert seen["target"].max() <= tas.normalize_max
        assert set(runner.running_validation_metrics.running_metrics) >= {"tas/record", "mae_loss"}


def test_crcm_emulator_custom_emission_names_set_linear_inputs():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(
                tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas"], emission_names=["CO2", "CH4"]
            ),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        runner.dataset = CRCMEmulatorMockDataset(
            num_samples=4,
            num_input_channels=2,
            num_output_channels=1,
            tile_size=128,
            coarsen_factor=4,
            emission_names=config.data.emission_names,
        )
        runner.init_unet()
        batch = next(iter(td.DataLoader(runner.dataset, 4)))
        assert runner.dataset.num_linear_inputs == 4
        assert runner.models["UNet"].linear_embedding.sequential_block[0].in_features == 4
        assert {"CO2", "CH4"} <= batch.keys() and "N2O" not in batch
        _, _, output = runner.forward_batch(batch)
        assert output.shape[0] == 4


def _celsius_config(
    tmp_dir: str, mode: str = "celsius", variable: str = "tas", **loss_kwargs: Any
) -> CRCMEmulatorConfig:
    return CRCMEmulatorConfig(
        experiment_name="test",
        paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
        preprocessing=CRCMEmulatorPreprocessingConfig(
            gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
            crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
        ),
        data=CRCMEmulatorDataConfig(
            tile_size=128,
            coarsen_factor=4,
            batch_size=4,
            crcm_variables=[variable],
            target_normalization={variable: cast(Any, mode)},
        ),
        loss=CRCMEmulatorLossConfig(**loss_kwargs),
        model=CRCMEmulatorModelConfig(kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None),
        training=CRCMEmulatorTrainingConfig(device="cpu"),
    )


def test_crcm_emulator_celsius_target_normalization_is_denormalized_to_kelvin():
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=_celsius_config(tmp_dir))
        dataset = CRCMEmulatorMockDataset(
            num_samples=2, num_input_channels=2, num_output_channels=1, tile_size=128, coarsen_factor=4
        )
        runner.dataset = dataset
        runner.init_unet()
        seen: dict[str, torch.Tensor] = {}

        class RecordMetric:
            allow_per_batch_evaluation = True

            def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
                seen["target"] = target_data
                return target_data.amax(dim=(0, 2, 3))

        class RecordMetricConfig(BaseMetricConfig):
            name: Literal["record"] = "record"

        batch = next(iter(td.DataLoader(dataset, 2)))
        runner.evaluation_step(batch, custom_metrics=[{"config": RecordMetricConfig(), "function": RecordMetric()}])
        assert seen["target"].numpy() == pytest.approx((batch["target"] + 273.15).numpy())


@pytest.mark.parametrize(("variable", "mode"), [("tas", "celsius"), ("pr", "mm_per_day")])  # type: ignore[untyped-decorator]
def test_crcm_emulator_unit_only_target_normalization_is_incompatible_with_ssim(variable: str, mode: str) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        with pytest.raises(ValueError, match="ssim"):
            crcm_emulator_training.CRCMEmulatorTrainingFromConfig(
                config=_celsius_config(tmp_dir, mode, variable, default={"ssim": 1.0})
            )


def test_crcm_emulator_asymmetric_mae_validation_and_training_loss(tmp_path: Path) -> None:
    gamma_path = tmp_path / "pr_gamma_params.nc"
    xarray.Dataset(
        {
            "alpha": (("rlat", "rlon"), np.full((16, 16), 1.0, dtype=np.float32)),
            "scale": (("rlat", "rlon"), np.full((16, 16), 5.0, dtype=np.float32)),
        }
    ).to_netcdf(gamma_path, engine="h5netcdf")

    # Missing gamma_params_path and no training data in an empty output directory
    empty_dir = tmp_path / "empty_out"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="gamma_params_path"):
        crcm_emulator_training.CRCMEmulatorTrainingFromConfig(
            config=_celsius_config(str(empty_dir), "mm_per_day", "pr", default={"asymmetric_mae": 1.0})
        )
    # Auto-loads <paths.output>/pr_gamma_params.nc when gamma_params_path is omitted
    auto_runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(
        config=_celsius_config(str(tmp_path), "mm_per_day", "pr", default={"asymmetric_mae": 1.0})
    )
    assert isinstance(auto_runner.loss_functions["asymmetric_mae"], AsymmetricMAELoss)
    # Non-pr variable
    with pytest.raises(ValueError, match="only supported for 'pr'"):
        crcm_emulator_training.CRCMEmulatorTrainingFromConfig(
            config=_celsius_config(
                str(tmp_path), "celsius", "tas", default={"asymmetric_mae": 1.0}, gamma_params_path=gamma_path
            )
        )
    # Incompatible target normalization (min_max instead of mm_per_day)
    with pytest.raises(ValueError, match="mm_per_day"):
        crcm_emulator_training.CRCMEmulatorTrainingFromConfig(
            config=_celsius_config(
                str(tmp_path), "min_max", "pr", default={"asymmetric_mae": 1.0}, gamma_params_path=gamma_path
            )
        )

    # Valid multi-variable setup: tas uses mae, pr uses asymmetric_mae with mm_per_day
    config = CRCMEmulatorConfig(
        experiment_name="test",
        paths=CRCMEmulatorPathsConfig(output=tmp_path),
        preprocessing=CRCMEmulatorPreprocessingConfig(
            gcm=CRCMEmulatorSourcePreprocessingConfig(path=tmp_path / "gcm_preprocessing"),
            crcm=CRCMEmulatorSourcePreprocessingConfig(path=tmp_path / "crcm_preprocessing"),
        ),
        data=CRCMEmulatorDataConfig(
            tile_size=128,
            coarsen_factor=4,
            batch_size=4,
            crcm_variables=["tas", "pr"],
            target_normalization={"pr": "mm_per_day"},
        ),
        loss=CRCMEmulatorLossConfig(
            default={"mae": 1.0},
            variables={"pr": {"asymmetric_mae": 1.0}},
            gamma_params_path=gamma_path,
        ),
        model=CRCMEmulatorModelConfig(kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None),
        training=CRCMEmulatorTrainingConfig(device="cpu"),
    )
    runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
    target = torch.stack([torch.zeros(2, 16, 16), torch.full((2, 16, 16), 20.0)], dim=1)
    output = torch.stack([torch.ones(2, 16, 16), torch.full((2, 16, 16), 10.0)], dim=1)
    loss, metrics = runner.training_loss_computation(target, output)
    assert metrics["tas/mae_loss"].item() == pytest.approx(1.0)
    assert metrics["pr/asymmetric_mae_loss"].item() > 10.0
    assert "tas/asymmetric_mae_loss" not in metrics
    assert loss.item() == pytest.approx((metrics["tas/mae_loss"].item() + metrics["pr/asymmetric_mae_loss"].item()) / 2)


def _baseline_runner(
    tmp_dir: str, log_interpolation_baseline: bool, baselines_out_dirs: dict[str, Path]
) -> crcm_emulator_training.CRCMEmulatorTrainingFromConfig:
    config = CRCMEmulatorConfig(
        experiment_name="test",
        paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir), baselines_out_dirs=baselines_out_dirs),
        preprocessing=CRCMEmulatorPreprocessingConfig(
            gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
            crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
        ),
        data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=4, crcm_variables=["tas", "pr"]),
        model=CRCMEmulatorModelConfig(kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None),
        training=CRCMEmulatorTrainingConfig(log_interpolation_baseline=log_interpolation_baseline),
    )
    runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
    # Set after init, so that the mock dataset is used
    preprocessing = runner.config.preprocessing.model_copy(update={"simulations": [["GCM", "ssp245", "r1"]]})
    runner.config = runner.config.model_copy(update={"preprocessing": preprocessing})
    runner.experiment_logger.experiment = MagicMock()
    return runner


def test_evaluate_uses_active_metric_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _baseline_runner(str(tmp_path), False, {})
    target = torch.zeros(2, 2, 1, 2)
    output = torch.ones_like(target)
    output[:, 1] = -1.0
    monkeypatch.setattr(runner, "forward_batch", MagicMock(return_value=(target, target, output)))
    results = runner.evaluate(
        td.DataLoader([{}], batch_size=None),
        evaluation_metrics=[DaysAboveThresholdConfig(variables=["tas", "pr"], threshold=290.0, days_per_year=4.0)],
    )
    assert results["tas/days_above_threshold_threshold_290_days_per_year_4"] == pytest.approx(4.0)
    assert results["pr/days_above_threshold_threshold_290_days_per_year_4"] == pytest.approx(0.0)


def test_crcm_emulator_interpolation_baseline_logged_as_constant_line(monkeypatch):
    evaluate = MagicMock(return_value={"tas/rmse": 1.5})
    monkeypatch.setattr(crcm_emulator_training.InterpolationBaseline, "evaluate", evaluate)
    with tempfile.TemporaryDirectory() as tmp_dir:
        Path(tmp_dir, "interpolation_baseline_GCM_ssp245_r1.zarr").mkdir()
        runner = _baseline_runner(tmp_dir, True, {"interpolation": Path(tmp_dir)})
        runner.score_interpolation_baseline()
        runner.total_iterations = 7
        runner.log_validation_metrics_to_experiment(epoch=1)
        expected = {"tas/interpolation_baseline_validation_rmse": 1.5}
        assert evaluate.call_args.kwargs["split"] == "validation"
        baseline_steps = [
            call.kwargs["step"]
            for call in runner.experiment_logger.experiment.log_metrics.call_args_list
            if call.args[0] == expected
        ]
        assert baseline_steps == [0, 7]


@pytest.mark.parametrize(
    ("log_interpolation_baseline", "baselines_out_dirs", "create_zarr"),
    [(False, None, True), (True, {}, True), (True, None, False)],
    ids=["disabled", "no_path", "missing_zarr"],
)
def test_crcm_emulator_interpolation_baseline_skipped(
    monkeypatch, log_interpolation_baseline, baselines_out_dirs, create_zarr
):
    evaluate = MagicMock()
    monkeypatch.setattr(crcm_emulator_training.InterpolationBaseline, "evaluate", evaluate)
    with tempfile.TemporaryDirectory() as tmp_dir:
        dirs = {"interpolation": Path(tmp_dir)} if baselines_out_dirs is None else baselines_out_dirs
        if create_zarr:
            Path(tmp_dir, "interpolation_baseline_GCM_ssp245_r1.zarr").mkdir()
        runner = _baseline_runner(tmp_dir, log_interpolation_baseline, dirs)
        runner.score_interpolation_baseline()
        evaluate.assert_not_called()
        assert runner.interpolation_baseline_metrics == {}


def test_crcm_emulator_test_logs_best_checkpoint_metrics(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _baseline_runner(tmp_dir, False, {})
        monkeypatch.setattr(runner, "build_test_data_loaders", lambda: {"hist": ["batch"]})
        monkeypatch.setattr(runner, "load_state", MagicMock(side_effect=lambda *args, **kwargs: None))
        monkeypatch.setattr(runner, "evaluate", lambda *args, **kwargs: {"tas/rmse": 0.5})
        runner.total_iterations, runner.epoch_counter = 12, 3
        assert runner.test() == {"tas/rmse_hist": 0.5}
        runner.load_state.assert_called_once_with(Path(tmp_dir), tag="best")
        call = runner.experiment_logger.experiment.log_metrics.call_args
        assert call.args[0] == {"tas/test_rmse_hist": 0.5, "test_checkpoint_epoch": 3}
        assert call.kwargs["step"] == 12


def test_crcm_emulator_test_skipped_without_test_data():
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _baseline_runner(tmp_dir, False, {})
        assert runner.test() == {}
        runner.experiment_logger.experiment.log_metrics.assert_not_called()


@pytest.mark.parametrize(
    ("saved_metrics", "scored"),
    [({"tas/rmse_hist": 1.0, "pr/rmse_hist": 2.0, "tas/ccc_hist": 0.5}, False), ({"tas/rmse_hist": 1.0}, True)],
    ids=["complete", "incomplete"],
)
def test_crcm_emulator_interpolation_baseline_read_from_json(monkeypatch, saved_metrics, scored):
    evaluate = MagicMock(return_value={"tas/rmse_hist": 3.0, "pr/rmse_hist": 4.0})
    monkeypatch.setattr(crcm_emulator_training.InterpolationBaseline, "evaluate", evaluate)
    with tempfile.TemporaryDirectory() as tmp_dir:
        Path(tmp_dir, "interpolation_baseline_GCM_ssp245_r1.zarr").mkdir()
        Path(tmp_dir, "interpolation_baseline_validation_results.json").write_text(
            json.dumps({"metrics": saved_metrics})
        )
        runner = _baseline_runner(tmp_dir, True, {"interpolation": Path(tmp_dir)})
        period = {"hist": [datetime(2000, 1, 1), datetime(2000, 1, 2)]}
        runner.config = runner.config.model_copy(
            update={
                "data": runner.config.data.model_copy(update={"validation_periods": period}),
                "training": runner.config.training.model_copy(update={"validation_metrics": [RMSEConfig()]}),
            }
        )
        runner.score_interpolation_baseline()
        expected = (
            {"tas/rmse_hist": 3.0, "pr/rmse_hist": 4.0} if scored else {"tas/rmse_hist": 1.0, "pr/rmse_hist": 2.0}
        )
        assert evaluate.call_count == (1 if scored else 0)
        assert runner.interpolation_baseline_metrics == {
            f"{variable}/interpolation_baseline_validation_rmse_hist": value
            for variable, value in zip(("tas", "pr"), expected.values(), strict=True)
        }
        saved = json.loads(Path(tmp_dir, "interpolation_baseline_validation_results.json").read_text())["metrics"]
        assert saved == (expected if scored else saved_metrics)


class _DatedMockDataset(CRCMEmulatorMockDataset):
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item.update(
            simulation="CNRM-ESM2-1_historical_r1i1p1f2", year=np.array(2000), month=np.array(1), day=np.array(idx + 2)
        )
        return item


def test_crcm_emulator_evaluate_saves_predictions():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            paths=CRCMEmulatorPathsConfig(output=Path(tmp_dir)),
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "gcm_preprocessing")),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir, "crcm_preprocessing")),
            ),
            data=CRCMEmulatorDataConfig(tile_size=128, coarsen_factor=4, batch_size=2, crcm_variables=["tas", "pr"]),
            model=CRCMEmulatorModelConfig(
                kernel_size=3, initial_num_of_hidden_channels=8, depth=2, reduction_ratio=None
            ),
            loss=CRCMEmulatorLossConfig(),
            training=CRCMEmulatorTrainingConfig(nb_of_epochs=1, device="cpu"),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        dataset = _DatedMockDataset(
            num_samples=3, num_input_channels=2, num_output_channels=2, tile_size=128, coarsen_factor=4
        )
        runner.dataset = dataset
        runner.init_unet()
        data_loader = td.DataLoader(dataset, 2, shuffle=False)
        writer = PredictionZarrWriter(
            output_directory=Path(tmp_dir),
            prefix="test",
            start_datetime=datetime(2000, 1, 1),
            end_datetime=datetime(2000, 1, 5),
            variable_names=["tas", "pr"],
            institution="test",
            method="UNet",
            tile_size=128,
            chunk_size=2,
        )
        runner.evaluate(data_loader, prediction_writer=writer)

        # days 2, 3 and 4 of the month are saved, the others are left empty
        saved = xarray.open_zarr(Path(tmp_dir, "test_CNRM-ESM2-1_historical_r1i1p1f2.zarr"))
        assert saved["is_computed"].values.tolist() == [[0, 1, 1, 1, 0]] * 2
        item = dataset[1]
        runner.set_eval_mode()
        with torch.no_grad():
            _, _, output = runner.forward_batch(
                {k: torch.as_tensor(v)[None] for k, v in item.items() if k != "simulation"}
            )
        expected = denormalize_crcm(output, ["tas", "pr"])[0].numpy()
        np.testing.assert_allclose(saved["tas"].values[2], expected[0], rtol=1e-4)
        np.testing.assert_allclose(saved["pr"].values[2], expected[1], rtol=1e-4)


def test_reservoir_based_validation_metric_figures():
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir)),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir)),
            ),
            data=CRCMEmulatorDataConfig(
                crcm_variables=["tas", "pr"],
                emission_names=[],
                training_periods={
                    "historical": [datetime(1951, 1, 1), datetime(1984, 12, 31)],
                    "future": [datetime(2015, 1, 1), datetime(2069, 12, 31)],
                },
                validation_periods={
                    "historical": [datetime(1985, 1, 1), datetime(1999, 12, 31)],
                    "future": [datetime(2070, 1, 1), datetime(2084, 12, 31)],
                },
            ),
            training=CRCMEmulatorTrainingConfig(
                validation_metrics=[
                    SpatioTemporalDistributionConfig(
                        reservoir_size=1000,
                        plot=BasePlotConfig(figure_type="violin_plot", figure_kwargs={"sampling_threshold": 5}),
                    ),
                    TemporalQuantileBiasMapConfig(
                        reservoir_size=1000,
                        quantile=0.75,
                        plot=BasePlotConfig(figure_type="nd_plot", figure_kwargs={"reverse_i": True}),
                    ),
                ]
            ),
            logger=ExperimentLoggerConfig(disabled=True, offline_directory=Path(tmp_dir)),
        )
        runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
        # Overwriting UNet for test
        runner.models["UNet"] = UNet(
            in_channels=3,
            out_channels=2,
            kernel_size=3,
            initial_nb_of_hidden_channels=8,
            depth=2,
            resolution_increase_layers=2,
            go_to_1x1=True,
            h_in=32,
            w_in=32,
            linear_size=2,
            reduction_ratio=None,
            linear_embedding_sizes=[32, 64],
        )
        runner.optimizers["UNet"] = NeuralNetworksManager.optimizer_setup(
            runner.models["UNet"].parameters(), runner.config.optimizer
        )
        for _ in range(2):
            item = {
                "input_first_block": torch.rand((4, 3, 32, 32)),
                "target": torch.rand((4, 2, 128, 128)),
                "month": torch.randint(1, 13, (4,)),
                "day": torch.randint(1, 32, (4,)),
            }
            runner.validation_step(item)
        assert "_reservoir_1000" in runner.running_validation_metrics.running_metrics
        assert len(runner.running_validation_metrics.running_metrics["_reservoir_1000"]) == 2
        assert len(runner.running_validation_metrics.running_metrics["_reservoir_1000"][0]) == 2
        assert isinstance(runner.running_validation_metrics.running_metrics["_reservoir_1000"][0][0], SampleReservoir)
        assert runner.running_validation_metrics.running_metrics["_reservoir_1000"][0][0].n_seen == 8
        metric_name = "spatio_temporal_distribution_reservoir_size_1000"
        assert metric_name in runner.running_validation_metrics.shared_states
        assert runner.running_validation_metrics.shared_states[metric_name] == "_reservoir_1000"
        metric_name = "temporal_quantile_bias_map_reservoir_size_1000_quantile_0p75"
        assert metric_name in runner.running_validation_metrics.shared_states
        assert runner.running_validation_metrics.shared_states[metric_name] == "_reservoir_1000"
        runner.consolidation("historical")
        metric_name = "tas/spatio_temporal_distribution_reservoir_size_1000_historical"
        assert metric_name in runner.validation_diagnostics
        assert runner.validation_diagnostics[metric_name].shape == (2, 128 * 128 * 8)
        metric_name = "tas/temporal_quantile_bias_map_reservoir_size_1000_quantile_0p75_historical"
        assert metric_name in runner.validation_diagnostics
        assert runner.validation_diagnostics[metric_name].shape == (128, 128)
        metric_name = "pr/temporal_quantile_bias_map_reservoir_size_1000_quantile_0p75_historical"
        assert metric_name in runner.validation_diagnostics
        assert runner.validation_diagnostics[metric_name].shape == (128, 128)
        # runner.validation_consolidate()
        runner.log_validation_metrics_to_experiment(epoch=1)
        assert Path(
            tmp_dir, "validation_tas-spatio_temporal_distribution_reservoir_size_1000_historical-0.png"
        ).is_file()
        assert Path(
            tmp_dir, "validation_pr-spatio_temporal_distribution_reservoir_size_1000_historical-0.png"
        ).is_file()
        assert Path(
            tmp_dir, "validation_tas-temporal_quantile_bias_map_reservoir_size_1000_quantile_0p75_historical-0.png"
        ).is_file()
        assert Path(
            tmp_dir, "validation_pr-temporal_quantile_bias_map_reservoir_size_1000_quantile_0p75_historical-0.png"
        ).is_file()


class _FakeGCMDataset:
    """GCM zarr stand-in: cell (ci, cj) holds a sine of frequency index 1 + (ci % 4) * 4 + (cj % 4) over 64 days."""

    num_days = 64

    def __init__(self, num_cells: int) -> None:
        time = np.arange(self.num_days + 10)  # 10 extra days, so that gcm indices differ from row numbers
        cells_i, cells_j = np.meshgrid(np.arange(num_cells), np.arange(num_cells), indexing="ij")
        frequency_index = 1 + (cells_i % 4) * 4 + (cells_j % 4)
        data = np.sin(2 * np.pi * frequency_index[None] * time[:, None, None] / self.num_days)
        self.gcm = xarray.Dataset({"tas": (("time", "rlat", "rlon"), data)})
        self.valid_time_idx = {"GCM_ssp245_r1": [(gcm_idx, gcm_idx - 5) for gcm_idx in range(5, 5 + self.num_days)]}

    def get_open_dataset(self, dataset_type: str, key: str) -> xarray.Dataset:
        return self.gcm


def test_add_gcm_power_spectra_appends_the_spectrum_of_the_cells_under_the_box():
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())  # tile_size 128, coarsen_factor 4
    # pixels i 8, 12 -> cells 2, 3; pixels j 12, 16 -> cells 3, 4
    config = TemporalPowerSpectrumConfig(box_start=(8, 12), box_end=(15, 19), stride=4)
    name = config.unique_string("tas")
    runner.metric_config_mapping = {name: config}
    num_rows = _FakeGCMDataset.num_days // 2
    stage_01_result = torch.ones(num_rows, 3)
    results: dict[str, Any] = {name: stage_01_result, "tas/rmse": 1.0}

    runner.add_gcm_power_spectra(results=results, dataset=_FakeGCMDataset(num_cells=32), key=None)

    assert results["tas/rmse"] == 1.0
    assert results[name].shape == (num_rows, 4)
    assert torch.equal(results[name][:, :3], stage_01_result)
    gcm_power = results[name][:, 3]
    peak_frequency_indices = set((torch.nonzero(gcm_power > 1e-3 * gcm_power.max()).flatten() + 1).tolist())
    # cells (2, 3), (2, 4), (3, 3), (3, 4)
    assert peak_frequency_indices == {12, 9, 16, 13}


@pytest.mark.parametrize(("key", "expected_reads"), [("historical", 1), (None, 2)])
def test_add_gcm_power_spectra_reads_the_gcm_once_per_period_key(key, expected_reads):
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())
    config = TemporalPowerSpectrumConfig(box_start=(8, 12), box_end=(15, 19), stride=4)
    name = config.unique_string("tas")
    runner.metric_config_mapping = {name: config}
    dataset = _FakeGCMDataset(num_cells=32)
    dataset.get_open_dataset = MagicMock(return_value=dataset.gcm)  # type: ignore[method-assign]
    num_rows = _FakeGCMDataset.num_days // 2

    first_results: dict[str, Any] = {name: torch.ones(num_rows, 3)}
    runner.add_gcm_power_spectra(results=first_results, dataset=dataset, key=key)
    second_results: dict[str, Any] = {name: torch.ones(num_rows, 3)}
    runner.add_gcm_power_spectra(results=second_results, dataset=dataset, key=key)

    assert dataset.get_open_dataset.call_count == expected_reads
    assert torch.equal(second_results[name], first_results[name])


@pytest.mark.parametrize(
    ("variable", "num_rows", "crcm_units"),
    [("pr", 32, "kg m-2 s-1"), ("tas", 33, "K"), ("tas", 32, "degC")],
    ids=["variable_not_in_gcm_zarr", "row_count_mismatch", "units_mismatch"],
)
def test_add_gcm_power_spectra_keeps_two_curves_and_warns_when_the_gcm_does_not_fit(
    variable, num_rows, crcm_units, monkeypatch, caplog
):
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())
    monkeypatch.setattr(crcm_variables[variable], "units", crcm_units)
    config = TemporalPowerSpectrumConfig(box_start=(8, 12), box_end=(15, 19), stride=4)
    name = config.unique_string(variable)
    runner.metric_config_mapping = {name: config}
    stage_01_result = torch.ones(num_rows, 3)
    results: dict[str, Any] = {name: stage_01_result}

    with caplog.at_level("WARNING"):
        runner.add_gcm_power_spectra(results=results, dataset=_FakeGCMDataset(num_cells=32), key="historical")

    assert results[name] is stage_01_result
    assert any(record.levelname == "WARNING" and name in record.getMessage() for record in caplog.records)


class _MockDatasetWithGCM(CRCMEmulatorMockDataset):
    """Mock samples for the model, with the raw GCM zarr of ``_FakeGCMDataset`` on the same days."""

    def __init__(self) -> None:
        super().__init__(num_samples=_FakeGCMDataset.num_days, tile_size=128, coarsen_factor=4)
        fake_gcm = _FakeGCMDataset(num_cells=32)
        self.gcm = fake_gcm.gcm
        self.valid_time_idx = fake_gcm.valid_time_idx

    def get_open_dataset(self, dataset_type: str, key: str) -> xarray.Dataset:
        return self.gcm


def test_validation_and_evaluate_report_the_gcm_curve():
    spectrum_config = TemporalPowerSpectrumConfig(variables=["tas"], box_start=(8, 12), box_end=(15, 19), stride=4)
    name = spectrum_config.unique_string("tas")
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())
    training = runner.config.training.model_copy(update={"validation_metrics": [spectrum_config]})
    inference = runner.config.inference.model_copy(update={"evaluation_metrics": [spectrum_config]})
    # set after init, so that no dataset is built from zarr files; the key names the period in the results
    data = runner.config.data.model_copy(
        update={"validation_periods": {"historical": [datetime(2000, 1, 1), datetime(2000, 3, 4)]}}
    )
    runner.config = runner.config.model_copy(update={"data": data, "training": training, "inference": inference})
    runner.dataset = _MockDatasetWithGCM()
    runner.init_unet()
    data_loader = td.DataLoader(runner.dataset, batch_size=4, shuffle=False)
    runner.validation_data_loaders = {"historical": data_loader}
    runner.validation_data_loader = data_loader
    num_rows = _FakeGCMDataset.num_days // 2

    runner.validation_loop(epoch=1)
    results = runner.evaluate(data_loader)

    assert runner.validation_diagnostics[f"{name}_historical"].shape == (num_rows, 4)
    assert results[name].shape == (num_rows, 4)
    assert torch.equal(results[name][:, 3], runner.validation_diagnostics[f"{name}_historical"][:, 3])
    assert set(runner.gcm_power_spectra) == {f"{name}_historical"}


def test_add_gcm_power_spectra_skips_simulations_without_days_in_the_period():
    # Every simulation gets an entry in valid_time_idx, e.g. the SSP simulation is empty in the historical period.
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())
    config = TemporalPowerSpectrumConfig(box_start=(8, 12), box_end=(15, 19), stride=4)
    name = config.unique_string("tas")
    runner.metric_config_mapping = {name: config}
    num_rows = _FakeGCMDataset.num_days // 2
    dataset = _FakeGCMDataset(num_cells=32)
    one_simulation_results: dict[str, Any] = {name: torch.ones(num_rows, 3)}
    runner.add_gcm_power_spectra(results=one_simulation_results, dataset=dataset, key=None)

    dataset.valid_time_idx["GCM_historical_r1"] = []
    results: dict[str, Any] = {name: torch.ones(num_rows, 3)}
    runner.add_gcm_power_spectra(results=results, dataset=dataset, key=None)

    torch.testing.assert_close(results[name], one_simulation_results[name])


def test_validation_and_evaluate_report_the_spatial_power_spectrum():
    spectrum_config = SpatialPowerSpectrumConfig(
        plot=BasePlotConfig(figure_type="power_spectrum", figure_kwargs={"domain": "spatial"})
    )
    names = [spectrum_config.unique_string(variable) for variable in ("tas", "pr")]
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())
        training = runner.config.training.model_copy(update={"validation_metrics": [spectrum_config]})
        inference = runner.config.inference.model_copy(update={"evaluation_metrics": [spectrum_config]})
        data = runner.config.data.model_copy(
            update={"validation_periods": {"historical": [datetime(2000, 1, 1), datetime(2000, 3, 4)]}}
        )
        runner.config = runner.config.model_copy(update={"data": data, "training": training, "inference": inference})
        # The fake GCM zarr holds tas only, so pr keeps target and prediction only.
        runner.dataset = _MockDatasetWithGCM()
        runner.init_unet()
        runner.experiment_logger.experiment = MagicMock()
        data_loader = td.DataLoader(runner.dataset, batch_size=4, shuffle=False)
        runner.validation_data_loaders = {"historical": data_loader}
        runner.validation_data_loader = data_loader
        nb_of_rows = 128 // 2

        # As in NNTraining, which runs validation without gradients; the loop also logs the figures.
        with torch.no_grad():
            runner.validation_loop(epoch=1)
        results = runner.evaluate(data_loader)
        paths = save_diagnostics(results, Path(tmp_dir), "test_validation", runner.metric_config_mapping)

        nb_of_gcm_rows = nb_of_rows // 4
        tas_name, pr_name = names
        tas_validation = runner.validation_diagnostics[f"{tas_name}_historical"]
        tas_evaluation = results[tas_name]
        assert tas_validation.shape == (nb_of_rows, 4)
        assert tas_evaluation.shape == (nb_of_rows, 4)
        assert torch.isfinite(tas_evaluation[:nb_of_gcm_rows, 3]).all()
        assert torch.isnan(tas_evaluation[nb_of_gcm_rows:, 3]).all()
        torch.testing.assert_close(tas_validation[:, 3], tas_evaluation[:, 3], equal_nan=True)
        assert runner.validation_diagnostics[f"{pr_name}_historical"].shape == (nb_of_rows, 3)
        assert results[pr_name].shape == (nb_of_rows, 3)
        assert np.isnan(np.load(Path(tmp_dir, f"test_validation_{tas_name.replace('/', '_')}.npy"))).any()
        for name in names:
            torch.testing.assert_close(results[name][:, 0], torch.arange(1, nb_of_rows + 1) / (128 * 12.2))
            assert Path(tmp_dir, f"test_validation_{name.replace('/', '_')}.npy") in paths
            assert Path(tmp_dir, f"test_validation_{name.replace('/', '_')}.png") in paths
        logged_figures = [
            call.kwargs["figure_name"] for call in runner.experiment_logger.experiment.log_figure.call_args_list
        ]
        spectrum_figures = [figure for figure in logged_figures if "spatial_power_spectrum" in figure]
        assert sorted(spectrum_figures) == sorted(f"validation_{name}_historical" for name in names)
        assert set(runner.gcm_power_spectra) == {f"{tas_name}_historical"}


class _FakePlaneWaveGCMDataset:
    """GCM zarr stand-in: a plane wave of 4 cycles across the 32 x 32 cells, amplitude changing each day."""

    num_days = 6
    num_cells = 32
    cycles = 4

    def __init__(self, axis: str) -> None:
        time = np.arange(self.num_days + 3)  # 3 extra days, so that gcm indices differ from row numbers
        positions = np.arange(self.num_cells)
        wave = np.sin(2 * np.pi * self.cycles * positions / self.num_cells)
        field = np.broadcast_to(wave[None, :], (self.num_cells, self.num_cells))
        if axis == "rlat":
            field = field.T
        data = (1.0 + time[:, None, None]) * field[None]
        self.gcm = xarray.Dataset({"tas": (("time", "rlat", "rlon"), data)})
        self.valid_time_idx = {"GCM_ssp245_r1": [(gcm_idx, gcm_idx - 2) for gcm_idx in range(2, 2 + self.num_days)]}

    def get_open_dataset(self, dataset_type: str, key: str) -> xarray.Dataset:
        return self.gcm


def _spatial_stage_01_result(tile_size: int, grid_spacing_km: float) -> torch.Tensor:
    nb_of_rows = tile_size // 2
    wavenumbers = torch.arange(1, nb_of_rows + 1, dtype=torch.float32) / (tile_size * grid_spacing_km)
    return torch.column_stack([wavenumbers, torch.ones(nb_of_rows), torch.ones(nb_of_rows)])


@pytest.mark.parametrize("axis", ["rlon", "rlat"])  # type: ignore[untyped-decorator]
def test_add_gcm_power_spectra_appends_the_spatial_spectrum_of_the_gcm(axis: str) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())  # tile_size 128, coarsen_factor 4
    config = SpatialPowerSpectrumConfig()
    name = config.unique_string("tas")
    runner.metric_config_mapping = {name: config}
    stage_01_result = _spatial_stage_01_result(tile_size=128, grid_spacing_km=config.grid_spacing_km)
    results: dict[str, Any] = {name: stage_01_result, "tas/rmse": 1.0}
    dataset = _FakePlaneWaveGCMDataset(axis=axis)

    runner.add_gcm_power_spectra(results=results, dataset=dataset, key=None)

    nb_of_gcm_rows = _FakePlaneWaveGCMDataset.num_cells // 2
    assert results["tas/rmse"] == 1.0
    assert results[name].shape == (128 // 2, 4)
    assert torch.equal(results[name][:, :3], stage_01_result)
    gcm_column = results[name][:, 3]
    assert torch.isfinite(gcm_column[:nb_of_gcm_rows]).all()
    assert torch.isnan(gcm_column[nb_of_gcm_rows:]).all()
    assert gcm_column[:nb_of_gcm_rows].argmax().item() == _FakePlaneWaveGCMDataset.cycles - 1
    fields = torch.from_numpy(dataset.gcm["tas"].values[2 : 2 + _FakePlaneWaveGCMDataset.num_days])
    _, expected_psd = radial_power_spectrum(fields=fields, grid_spacing_km=config.grid_spacing_km * 4)
    torch.testing.assert_close(gcm_column[:nb_of_gcm_rows], expected_psd.mean(dim=0).float())


def test_add_gcm_power_spectra_caches_the_spatial_spectrum_per_period_key() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())
    config = SpatialPowerSpectrumConfig()
    name = config.unique_string("tas")
    runner.metric_config_mapping = {name: config}
    dataset = _FakePlaneWaveGCMDataset(axis="rlon")
    dataset.get_open_dataset = MagicMock(return_value=dataset.gcm)  # type: ignore[method-assign]
    stage_01_result = _spatial_stage_01_result(tile_size=128, grid_spacing_km=config.grid_spacing_km)

    first_results: dict[str, Any] = {name: stage_01_result}
    runner.add_gcm_power_spectra(results=first_results, dataset=dataset, key="historical")
    second_results: dict[str, Any] = {name: stage_01_result}
    runner.add_gcm_power_spectra(results=second_results, dataset=dataset, key="historical")

    assert dataset.get_open_dataset.call_count == 1
    torch.testing.assert_close(second_results[name], first_results[name], equal_nan=True)
    assert set(runner.gcm_power_spectra) == {f"{name}_historical"}


@pytest.mark.parametrize(
    ("config", "result_spacing_km", "warning_text"),
    [
        (SpatialPowerSpectrumConfig(box_start=(2, 0)), 12.2, "not aligned"),
        (SpatialPowerSpectrumConfig(box_end=(127, 125)), 12.2, "not aligned"),
        (SpatialPowerSpectrumConfig(), 10.0, "wavenumbers"),
    ],
    ids=["unaligned_start", "unaligned_end", "wavenumber_mismatch"],
)
def test_add_gcm_power_spectra_keeps_three_spatial_curves_and_warns_when_the_gcm_does_not_fit(
    config, result_spacing_km, warning_text, caplog
):
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())  # tile_size 128, coarsen_factor 4
    name = config.unique_string("tas")
    runner.metric_config_mapping = {name: config}
    stage_01_result = _spatial_stage_01_result(tile_size=128, grid_spacing_km=result_spacing_km)
    results: dict[str, Any] = {name: stage_01_result}

    with caplog.at_level("WARNING"):
        runner.add_gcm_power_spectra(results=results, dataset=_FakePlaneWaveGCMDataset(axis="rlon"), key="historical")

    assert results[name] is stage_01_result
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert any(name in message and warning_text in message for message in warnings)
    assert not runner.gcm_power_spectra


def test_read_gcm_cells_joins_simulations_and_skips_empty_ones() -> None:
    dataset: Any = _FakePlaneWaveGCMDataset(axis="rlon")
    dataset.valid_time_idx = {"GCM_historical_r1": [], "GCM_ssp245_r1": [(3, 0), (5, 1)], "GCM_ssp245_r2": [(4, 2)]}

    series = crcm_emulator_training.read_gcm_cells(
        dataset=dataset, variable="tas", cells_i=np.array([1, 2]), cells_j=np.array([0, 3, 4])
    )

    assert series is not None
    expected = dataset.gcm["tas"].values[[3, 5, 4]][:, [1, 2]][:, :, [0, 3, 4]]
    np.testing.assert_array_equal(series.numpy(), expected)
    assert (
        crcm_emulator_training.read_gcm_cells(
            dataset=dataset, variable="pr", cells_i=np.array([1]), cells_j=np.array([1])
        )
        is None
    )


def test_evaluate_by_key_reports_reservoir_metrics_per_variable(tmp_path: Path) -> None:
    config = CRCMEmulatorConfig(
        experiment_name="test",
        preprocessing=CRCMEmulatorPreprocessingConfig(
            gcm=CRCMEmulatorSourcePreprocessingConfig(path=tmp_path),
            crcm=CRCMEmulatorSourcePreprocessingConfig(path=tmp_path),
        ),
        data=CRCMEmulatorDataConfig(crcm_variables=["tas"], emission_names=[]),
        inference=CRCMEmulatorInferenceConfig(
            evaluation_metrics=[
                TemporalQuantileBiasConfig(reservoir_size=100, quantile=0.75),
                TemporalQuantileBiasMapConfig(reservoir_size=100, quantile=0.75),
                SpatioTemporalDistributionConfig(reservoir_size=100),
            ]
        ),
        logger=ExperimentLoggerConfig(disabled=True, offline_directory=tmp_path),
    )
    runner = crcm_emulator_training.CRCMEmulatorTrainingFromConfig(config=config)
    runner.models["UNet"] = UNet(
        in_channels=3,
        out_channels=1,
        kernel_size=3,
        initial_nb_of_hidden_channels=8,
        depth=2,
        resolution_increase_layers=2,
        go_to_1x1=True,
        h_in=32,
        w_in=32,
        linear_size=2,
        reduction_ratio=None,
        linear_embedding_sizes=[32, 64],
    )
    batches = []
    for _ in range(2):
        batch = {
            "input_first_block": torch.rand((4, 3, 32, 32)),
            "target": torch.rand((4, 1, 128, 128)),
            "month": torch.randint(1, 13, (4,)),
            "day": torch.randint(1, 32, (4,)),
        }
        batches.append(batch)

    class DummyIterableDataset(td.IterableDataset):  # type: ignore[misc]
        def __init__(self, batches: list[Any]) -> None:
            self.batches = batches

        def __iter__(self) -> Any:
            return iter(self.batches)

    data_loader = td.DataLoader(DummyIterableDataset(batches), batch_size=None)

    results = runner.evaluate_by_key({"historical": data_loader})

    assert isinstance(results["tas/temporal_quantile_bias_reservoir_size_100_quantile_0p75_historical"], float)
    quantile_map = results["tas/temporal_quantile_bias_map_reservoir_size_100_quantile_0p75_historical"]
    assert quantile_map.shape == (128, 128)
    distribution = results["tas/spatio_temporal_distribution_reservoir_size_100_historical"]
    assert distribution.shape == (2, 8 * 128 * 128)
    assert not [name for name in results if name.startswith("_reservoir")]


def test_plot_data_transform_follows_the_result_kind_not_the_shape():
    with tempfile.TemporaryDirectory() as tmp_dir:
        runner = _two_variable_runner(tmp_dir, CRCMEmulatorLossConfig())
    spectrum_name = f"{SpatialPowerSpectrumConfig().unique_string('tas')}_historical"
    distribution_config = SpatioTemporalDistributionConfig(reservoir_size=100)
    distribution_name = f"{distribution_config.unique_string('tas')}_historical"
    runner.metric_config_mapping = {spectrum_name: SpatialPowerSpectrumConfig(), distribution_name: distribution_config}
    # A spectrum of a box 4 pixels wide has 2 rows, the same first dimension as target and output samples.
    two_row_spectrum = torch.rand(2, 4)
    samples = torch.rand(2, 100)

    spectrum_plot_data = runner.plot_data_transform(two_row_spectrum, name=spectrum_name)
    samples_plot_data = runner.plot_data_transform(samples, name=distribution_name)

    assert isinstance(spectrum_plot_data, np.ndarray)
    np.testing.assert_array_equal(spectrum_plot_data, two_row_spectrum.numpy())
    assert [side["label"] for side in samples_plot_data] == ["Target", "Output"]
    np.testing.assert_array_equal(samples_plot_data[1]["data"], samples[1].numpy())
