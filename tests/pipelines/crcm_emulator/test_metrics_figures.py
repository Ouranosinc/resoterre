import tempfile
from pathlib import Path

import torch

from resoterre.config import (
    BasePlotConfig,
    CRCMEmulatorConfig,
    CRCMEmulatorDataConfig,
    CRCMEmulatorInferenceConfig,
    CRCMEmulatorPreprocessingConfig,
    CRCMEmulatorSourcePreprocessingConfig,
)
from resoterre.config.crcm_emulator import ExperimentLoggerConfig
from resoterre.config.metrics import SpatioTemporalDistributionConfig, TemporalQuantileBiasMapConfig
from resoterre.pipelines.crcm_emulator import metrics
from resoterre.pipelines.crcm_emulator.crcm_emulator_training import CRCMEmulatorTrainingFromConfig
from resoterre.pipelines.crcm_emulator.crcm_emulator_workflow import crcm_emulator_metrics_mapping
from resoterre.plots.utils import figure_dispatcher


def test_bias_map_plot():
    metric = metrics.BiasMap()
    # ToDo: make values deterministic
    target = torch.randn(4, 2, 3, 3)  # Example target tensor with shape (batch, variables, height, width)
    output = torch.randn(4, 2, 3, 3)  # Example output tensor with shape (batch, variables, height, width)
    metric_result = metric(target, output)
    # This metric does not require consolidation
    plot_config = BasePlotConfig(
        figure_type="nd_plot",
        figure_kwargs={"reverse_i": True, "cmap": "coolwarm", "symmetric": True, "show_range": True},
    )
    # ToDo: need to dispatch plots per variables
    figure = figure_dispatcher(
        figure_type=str(plot_config.figure_type),
        data=metric_result[0, :, :].numpy(),
        title=f"validation-{metric.name}",
        figure_kwargs=plot_config.figure_kwargs,
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        figure.savefig(Path(tmp_dir, "bias_map.png"))
        pass  # Add breakpoint here to inspect the saved figure


def test_violin_plot():
    metric = metrics.SpatioTemporalDistribution(reservoir_size=100)
    target = torch.randn(365, 2, 3, 3)
    output = torch.randn(365, 2, 3, 3)
    x = torch.arange(0, 365, dtype=torch.float32)
    y_1 = torch.exp(-0.5 * ((x - 15) / 30) ** 2)
    y_2 = torch.exp(-0.5 * ((x - 195) / 35) ** 2)
    target[:, 0, 0, 0] = -15 * y_1 + 25 * y_2 + torch.randn(365) * 2
    y_1 = torch.exp(-0.5 * ((x - 10) / 30) ** 2)
    y_2 = torch.exp(-0.5 * ((x - 195) / 40) ** 2)
    output[:, 0, 0, 0] = -14 * y_1 + 26 * y_2 + torch.randn(365) * 2
    metric_result = metric(target, output)
    reducer_state = metric.reducer.accumulate(
        None, batch_value=metric_result, batch_size=-1
    )  # batch size is ignored here
    validation_result = metric.reducer.finalize(reducer_state)
    plot_config = BasePlotConfig(
        figure_type="violin_plot",
        figure_kwargs={"ylabel": "Temperature (deg. C)"},
    )
    # ToDo: need to dispatch plots per variables
    plot_data = [
        {"data": validation_result[0][0, :], "side": "low", "color": "red", "label": "Target", "alpha": 0.5},
        {"data": validation_result[1][0, :], "side": "high", "color": "dodgerblue", "label": "Output", "alpha": 0.5},
    ]
    figure = figure_dispatcher(
        figure_type=str(plot_config.figure_type),
        data=plot_data,
        title=f"validation-{metric.name}",
        figure_kwargs=plot_config.figure_kwargs,
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        figure.savefig(Path(tmp_dir, "violin_plot.png"))
        pass  # Add breakpoint here to inspect the saved figure


def test_violin_plot_in_log_validation_metrics_to_experiment():
    metric_config = SpatioTemporalDistributionConfig(reservoir_size=100)
    metric = metrics.SpatioTemporalDistribution(reservoir_size=100)
    target = torch.randn(365, 2, 3, 3)
    output = torch.randn(365, 2, 3, 3)
    x = torch.arange(0, 365, dtype=torch.float32)
    y_1 = torch.exp(-0.5 * ((x - 15) / 30) ** 2)
    y_2 = torch.exp(-0.5 * ((x - 195) / 35) ** 2)
    for v in range(2):
        for j in range(3):
            for k in range(3):
                target[:, v, j, k] = -15 * y_1 + 25 * y_2 + torch.randn(365) * 2
    y_1 = torch.exp(-0.5 * ((x - 10) / 30) ** 2)
    y_2 = torch.exp(-0.5 * ((x - 195) / 40) ** 2)
    for v in range(2):
        for j in range(3):
            for k in range(3):
                output[:, v, j, k] = -14 * y_1 + 26 * y_2 + torch.randn(365) * 2
    metric_result = metric(target, output)
    reducer_state = metric.reducer.accumulate(
        None, batch_value=metric_result, batch_size=-1
    )  # batch size is ignored here
    validation_result = metric.reducer.finalize(reducer_state)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir)),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir)),
            ),
            data=CRCMEmulatorDataConfig(crcm_variables=["tas", "pr"]),
            inference=CRCMEmulatorInferenceConfig(
                evaluation_metrics=[
                    SpatioTemporalDistributionConfig(reservoir_size=100, plot=BasePlotConfig(figure_type="violin_plot"))
                ]
            ),
            logger=ExperimentLoggerConfig(disabled=True, offline_directory=Path(tmp_dir)),
        )
        runner = CRCMEmulatorTrainingFromConfig(config=config)
        runner.metric_config_mapping = crcm_emulator_metrics_mapping(config)
        runner.validation_diagnostics = metrics.per_variable_metrics(
            metric_config, validation_result, config.data.crcm_variables
        )
        runner.log_validation_metrics_to_experiment(epoch=1)
        assert Path(tmp_dir, "validation_pr-spatio_temporal_distribution_reservoir_size_100-0.png").is_file()
        assert Path(tmp_dir, "validation_tas-spatio_temporal_distribution_reservoir_size_100-0.png").is_file()


def test_quantile_bias_map_in_log_validation_metrics_to_experiment():
    metric_config = TemporalQuantileBiasMapConfig(reservoir_size=250, quantile=0.95)
    metric = metrics.TemporalQuantileBiasMap(reservoir_size=250, quantile=0.95)
    target = torch.randn(365, 2, 3, 3)
    output = torch.randn(365, 2, 3, 3)
    x = torch.arange(0, 365, dtype=torch.float32)
    y_1 = torch.exp(-0.5 * ((x - 15) / 30) ** 2)
    y_2 = torch.exp(-0.5 * ((x - 195) / 35) ** 2)
    for v in range(2):
        for j in range(3):
            for k in range(3):
                target[:, v, j, k] = -15 * y_1 + 25 * y_2 + torch.randn(365) * 2
    y_1 = torch.exp(-0.5 * ((x - 10) / 30) ** 2)
    y_2 = torch.exp(-0.5 * ((x - 195) / 40) ** 2)
    for v in range(2):
        for j in range(3):
            for k in range(3):
                output[:, v, j, k] = -14 * y_1 + 26 * y_2 + torch.randn(365) * 2
    metric_result = metric(target, output)
    reducer_state = metric.reducer.accumulate(
        None, batch_value=metric_result, batch_size=-1
    )  # batch size is ignored here
    validation_result = metric.reducer.finalize(reducer_state)

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CRCMEmulatorConfig(
            experiment_name="test",
            preprocessing=CRCMEmulatorPreprocessingConfig(
                gcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir)),
                crcm=CRCMEmulatorSourcePreprocessingConfig(path=Path(tmp_dir)),
            ),
            data=CRCMEmulatorDataConfig(crcm_variables=["tas", "pr"]),
            inference=CRCMEmulatorInferenceConfig(
                evaluation_metrics=[
                    TemporalQuantileBiasMapConfig(
                        reservoir_size=250,
                        quantile=0.95,
                        plot=BasePlotConfig(figure_type="nd_plot", figure_kwargs={"reverse_i": True}),
                    )
                ]
            ),
            logger=ExperimentLoggerConfig(disabled=True, offline_directory=Path(tmp_dir)),
        )
        runner = CRCMEmulatorTrainingFromConfig(config=config)
        runner.metric_config_mapping = crcm_emulator_metrics_mapping(config)
        runner.validation_diagnostics = metrics.per_variable_metrics(
            metric_config, validation_result, config.data.crcm_variables
        )
        runner.log_validation_metrics_to_experiment(epoch=1)
        assert Path(
            tmp_dir, "validation_pr-temporal_quantile_bias_map_reservoir_size_250_quantile_0p95-0.png"
        ).is_file()
        assert Path(
            tmp_dir, "validation_tas-temporal_quantile_bias_map_reservoir_size_250_quantile_0p95-0.png"
        ).is_file()
