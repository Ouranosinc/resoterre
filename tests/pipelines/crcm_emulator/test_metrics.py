from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from pydantic import create_model
from scipy.stats import wasserstein_distance

from resoterre.config import BasePlotConfig
from resoterre.config.metrics import (
    BaseMetricConfig,
    BiasMapConfig,
    CCCConfig,
    MeanBiasConfig,
    RMSEConfig,
    SpatialPowerSpectrumConfig,
    SpatioTemporalDistributionConfig,
    TemporalPowerSpectrumConfig,
    TemporalQuantileBiasConfig,
    TemporalQuantileBiasMapConfig,
)
from resoterre.config.metrics_climate import DaysAboveThresholdConfig, DaysAboveThresholdMapConfig
from resoterre.data_management.data_io import SampleReservoir
from resoterre.datasets.crcm.crcm_variables import (
    check_target_normalization,
    crcm_variables,
    from_target_units,
    to_target_units,
)
from resoterre.ml.data_loader_utils import inverse_normalize
from resoterre.pipelines.crcm_emulator import metrics
from resoterre.plots.utils import figure_dispatcher


def test_custom_metric():
    class CustomMetricConfig(BaseMetricConfig):
        name: Literal["custom_metric"] = "custom_metric"
        param1: int = 7
        param2: float = 3.14
        param3: str = "default"

    config = CustomMetricConfig(variables=["tas", "pr"], plot=BasePlotConfig())
    assert config.variables == ("tas", "pr")
    assert "custom_metric" in BaseMetricConfig._registry


def test_custom_metric_to_key():
    class CustomMetricConfig(BaseMetricConfig):
        name: Literal["custom_metric"] = "custom_metric"
        param1: int = 7
        param2: float = 3.14
        param3: str = "default"

    config = CustomMetricConfig(variables=["tas", "pr"], plot=BasePlotConfig())
    hashable_config = config.to_key()
    assert isinstance(hashable_config, CustomMetricConfig)
    assert hashable_config.plot is None
    assert {hashable_config: None}


def test_custom_metric_unique_string():
    class CustomMetricConfig(BaseMetricConfig):
        name: Literal["custom_metric"] = "custom_metric"
        param1: int = 7
        param2: float = 3.14
        param3: str = "default"

    config = CustomMetricConfig(variables=["tas", "pr"], plot=BasePlotConfig())
    assert config.unique_string() == "custom_metric_param1_7_param2_3p14_param3_default"


def test_parent_model_validate():
    class CustomMetricConfig(BaseMetricConfig):
        name: Literal["custom_metric"] = "custom_metric"
        param1: int = 7
        param2: float = 3.14
        param3: str = "default"

    metric_config = BaseMetricConfig.model_validate(
        {"name": "custom_metric", "param1": 7, "param2": 3.14, "param3": "default"}
    )
    assert isinstance(metric_config, CustomMetricConfig)
    assert metric_config.param1 == 7
    assert metric_config.param2 == 3.14
    assert metric_config.param3 == "default"


def test_metrics_to_floats():
    result = metrics.metrics_to_floats({"a": torch.tensor(1.5), "b": torch.tensor([2.0])})
    assert result == {"a": 1.5, "b": 2.0}


def test_max_value_absolute_error():
    metric = metrics.MaxValueAbsoluteError()
    assert metric.name == "max_value_absolute_error"
    # (batch, variables, H, W): per image and variable |max(target) - max(output)|, then the mean
    target = torch.zeros(2, 2, 2, 2)
    output = torch.zeros(2, 2, 2, 2)
    target[0, 0, 0, 0] = 5.0  # |5 - 3| = 2
    output[0, 0, 1, 1] = 3.0
    output[0, 1, 0, 0] = 4.0  # |0 - 4| = 4, an overestimate does not cancel an underestimate
    assert metric(target, output).tolist() == pytest.approx([2.0 / 2, 4.0 / 2])


def test_days_above_threshold_map() -> None:
    config = DaysAboveThresholdMapConfig(threshold=303.15)
    metric = metrics._build_metric(config)
    assert isinstance(metric, metrics.DaysAboveThresholdMap)
    assert metric.name == "days_above_threshold_map"
    target = torch.zeros(2, 2, 2, 2)
    output = torch.zeros(2, 2, 2, 2)
    target[0, 0, 0, 0] = 305.0  # above threshold
    output[0, 0, 1, 1] = 303.0  # below threshold
    output[0, 1, 0, 0] = 304.0  # above threshold
    result = metric(target, output, threshold=303.15)
    expected = torch.tensor([[[-1, 0], [0, 0]], [[1, 0], [0, 0]]])
    torch.testing.assert_close(result, expected)


def test_yearly_days_above_threshold_map_consolidation() -> None:
    config = DaysAboveThresholdMapConfig(threshold=303.15, days_per_year=4.0)
    assert config.unique_string() == "days_above_threshold_map_threshold_303p15_days_per_year_4"
    key = config.unique_string("tas")
    assert key == "tas/days_above_threshold_map_threshold_303p15_days_per_year_4"
    metric = metrics._build_metric(config)
    running_map: metrics.RunningMetrics = metrics.RunningMetrics()

    first_target = torch.zeros(2, 1, 1, 2)
    first_output = torch.zeros_like(first_target)
    first_target[0, 0, 0, 0] = 304.0
    first_target[1, 0, 0, 1] = 304.0

    second_target = torch.zeros(2, 1, 1, 2)
    second_output = torch.zeros_like(second_target)
    second_output[0, 0, 0, 0] = 304.0

    for target, output in ((first_target, first_output), (second_target, second_output)):
        map_batch = metrics.per_variable_metrics(config, metric(target, output), ["tas"])
        metrics.running_consolidation(running_map, map_batch, {key: config}, batch_size=2)

    annual_map = metrics.consolidation(running_map, {key: config})[key]
    torch.testing.assert_close(annual_map, torch.tensor([[0.0, -1.0]]))


def test_yearly_days_above_threshold_rmse_consolidation() -> None:
    config = DaysAboveThresholdConfig(threshold=303.15, days_per_year=4.0)
    assert config.unique_string() == "days_above_threshold_threshold_303p15_days_per_year_4"
    key = config.unique_string("tas")
    assert key == "tas/days_above_threshold_threshold_303p15_days_per_year_4"
    metric_functions = metrics.build_metrics([config])
    rmse_metric = metric_functions[config]
    running_rmse: metrics.RunningMetrics = metrics.RunningMetrics()

    first_target = torch.zeros(2, 1, 1, 2)
    first_output = torch.zeros_like(first_target)
    first_target[0, 0, 0, 0] = 304.0
    first_target[1, 0, 0, 1] = 304.0

    second_target = torch.zeros(2, 1, 1, 2)
    second_output = torch.zeros_like(second_target)
    second_output[0, 0, 0, 0] = 304.0

    for target, output in ((first_target, first_output), (second_target, second_output)):
        rmse_batch = metrics.per_variable_metrics(config, rmse_metric(target, output), ["tas"])
        metrics.running_consolidation(
            running_rmse,
            rmse_batch,
            {key: config},
            batch_size=2,
        )

    annual_rmse = metrics.consolidation(running_rmse, {key: config})[key]
    assert annual_rmse == pytest.approx((0.5) ** 0.5)


@pytest.mark.parametrize("metric_config", [DaysAboveThresholdConfig, DaysAboveThresholdMapConfig])  # type: ignore[untyped-decorator]
def test_metric_configuration_is_isolated(metric_config: type[BaseMetricConfig]) -> None:
    kwargs = {"threshold": 310.0, "days_per_year": 4.0}
    config_default = metric_config(threshold=303.15)
    config = metric_config(**kwargs)
    configured = metrics.build_metrics([config])
    defaults = metrics.build_metrics([config_default])
    target = torch.zeros(1, 1, 1, 2)
    output = torch.tensor([[[[305.0, 311.0]]]])
    torch.testing.assert_close(configured[config](target, output), torch.tensor([[[0, 1]]]))
    torch.testing.assert_close(defaults[config_default](target, output), torch.tensor([[[1, 1]]]))
    reducer = metrics.reducer_for_metric(config)
    assert reducer is configured[config].reducer
    assert defaults[config_default].reducer.days_per_year == DaysAboveThresholdConfig(threshold=303.15).days_per_year


def test_configured_metrics_preserve_loss_and_unknown_fallbacks() -> None:
    class UnknownMetricConfig(BaseMetricConfig):
        name: Literal["unknown_metric"] = "unknown_metric"

    config_1 = RMSEConfig()
    config_2 = CCCConfig()
    metric_functions = metrics.build_metrics([config_1, config_2])
    assert isinstance(metric_functions[config_2], metrics.CCC)
    for key in ("loss", "mse_loss", "mae_loss", "tas/ssim_loss"):
        assert isinstance(metrics.reducer_for_key(key, {}), metrics.SampleMeanReducer)
    assert isinstance(metrics.reducer_for_metric(UnknownMetricConfig()), metrics.BatchMeanReducer)


def test_per_variable_metrics():
    config = RMSEConfig()
    result = metrics.per_variable_metrics(config, torch.tensor([1.0, 2.0]), ["tas", "pr"])
    assert {name: value.item() for name, value in result.items()} == {"tas/rmse": 1.0, "pr/rmse": 2.0}


def test_per_variable_metrics_skip_variable():
    config = RMSEConfig(variables=["tas"])
    result = metrics.per_variable_metrics(config, torch.tensor([1.0, 2.0]), ["tas", "pr"])
    assert {name: value.item() for name, value in result.items()} == {"tas/rmse": 1.0}


def test_metrics_are_reported_per_variable():
    target = torch.zeros(2, 2, 3, 3)
    output = torch.zeros(2, 2, 3, 3)
    output[:, 1] = 2.0  # only the second variable has an error
    assert metrics.RMSE()(target, output).tolist() == pytest.approx([0.0, 2.0])


def test_reducer_lookup_handles_metric_prefixes_and_fallbacks() -> None:
    class UnknownMetricConfig(BaseMetricConfig):
        name: Literal["unknown_metric"] = "unknown_metric"

    expected_reducers = [
        (RMSEConfig(variables=["tas"]), metrics.SampleMeanReducer),
        (UnknownMetricConfig(), metrics.BatchMeanReducer),
        (CCCConfig(), metrics.SampleMeanReducer),
        (DaysAboveThresholdMapConfig(variables=["tas"], threshold=303.15), metrics.YearlyMeanReducer),
        (DaysAboveThresholdConfig(variables=["pr"], threshold=303.15), metrics.AnnualizedSpatialRMSEReducer),
    ]
    for config, reducer_class in expected_reducers:
        assert isinstance(metrics.reducer_for_metric(config), reducer_class)


def test_consolidation_supports_all_reductions() -> None:
    class MinMetricConfig(BaseMetricConfig):
        name: Literal["min"] = "min"

    class MaxMetricConfig(BaseMetricConfig):
        name: Literal["max"] = "max"

    class SumMetricConfig(BaseMetricConfig):
        name: Literal["sum"] = "sum"

    configs = {"test_max": MaxMetricConfig(), "test_min": MinMetricConfig(), "test_sum": SumMetricConfig()}
    running: metrics.RunningMetrics = metrics.RunningMetrics()
    for batch_size, value in ((4, 3.0), (4, 7.0), (1, 2.0)):
        batch = {f"test_{r}": torch.tensor(value) for r in ("max", "min", "sum")}
        metrics.running_consolidation(running, batch, configs, batch_size)
    assert metrics.consolidation(running, configs) == {
        "test_max": 7.0,
        "test_min": 2.0,
        "test_sum": 12.0,
    }


def test_consolidation_weights_losses_by_batch_size():
    class UnknownMetricConfig(BaseMetricConfig):
        name: Literal["unknown_metric"] = "unknown_metric"

    configs = {"mse_loss": RMSEConfig(), "some_other_metric": UnknownMetricConfig()}
    running: metrics.RunningMetrics = metrics.RunningMetrics()
    # 128 samples with zero error, then a partial batch of 1 sample with a squared error of 100
    for batch_size, value in ((128, 0.0), (1, 100.0)):
        metrics.running_consolidation(
            running,
            {"mse_loss": torch.tensor(value), "some_other_metric": torch.tensor(value)},
            configs,
            batch_size,
        )
    result = metrics.consolidation(running, configs=configs)
    assert result["mse_loss"] == pytest.approx(100 / 129)
    assert result["some_other_metric"] == pytest.approx(50.0)


def test_consolidation_empty():
    assert metrics.consolidation(metrics.RunningMetrics(), configs={}) == {}


def test_rmse():
    rmse = metrics.RMSE()
    assert rmse(torch.ones(2, 1, 2, 2), torch.ones(2, 1, 2, 2)).item() == 0.0
    # two images of one variable, with a constant error of 1 and 3: the mean of the per-image RMSE
    target = torch.zeros(2, 1, 2, 2)
    output = torch.stack([torch.ones(1, 2, 2), 3 * torch.ones(1, 2, 2)])
    assert rmse(target, output).item() == pytest.approx(2.0)


def test_ccc():
    ccc = metrics.CCC()
    target = torch.arange(1.0, 5.0).reshape(1, 1, 2, 2)
    assert ccc(target, target).item() == pytest.approx(1.0)
    # perfectly correlated but biased and scaled: the CCC is lower than the Pearson correlation of 1
    assert ccc(target, 2 * target + 1).item() == pytest.approx(2 * 2.5 / (1.25 + 5.0 + 3.5**2))
    assert ccc(target, -target).item() < 0.0
    # constant images do not produce NaN
    assert not torch.isnan(ccc(torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2)))


def test_ccc_is_computed_per_image_and_variable():
    ccc = metrics.CCC()
    torch.manual_seed(0)
    target = torch.randn(3, 2, 4, 4)
    target[:, 1] += 100.0  # variables with very different means, pooling them would inflate the CCC
    output = target + 0.5 * torch.randn(3, 2, 4, 4)
    expected = [
        torch.stack([ccc(target[i : i + 1, j : j + 1], output[i : i + 1, j : j + 1]) for i in range(3)]).mean().item()
        for j in range(2)
    ]
    assert ccc(target, output).tolist() == pytest.approx(expected)


def test_wasserstein_distance():
    metric = metrics.WassersteinDistance()
    assert metric.name == "wasserstein_distance"
    target = torch.randn(1, 1, 4, 4)
    assert metric(target, target).item() == pytest.approx(0.0)
    # same values in another spatial arrangement: identical distributions
    shuffled = target.reshape(-1)[torch.randperm(16)].reshape(1, 1, 4, 4)
    assert metric(target, shuffled).item() == pytest.approx(0.0, abs=1e-6)
    # a constant shift of the distribution moves it by that amount
    assert metric(target, target + 2.5).item() == pytest.approx(2.5, rel=1e-5)


def test_wasserstein_distance_matches_scipy_per_image_and_variable():
    torch.manual_seed(0)
    target = torch.randn(3, 2, 4, 4)
    output = 1.5 * torch.randn(3, 2, 4, 4) + 0.5
    expected = [
        sum(wasserstein_distance(target[i, j].flatten().numpy(), output[i, j].flatten().numpy()) for i in range(3)) / 3
        for j in range(2)
    ]
    assert metrics.WassersteinDistance()(target, output).tolist() == pytest.approx(expected, rel=1e-5)


def test_bias_map():
    metric = metrics.BiasMap()
    assert metric.name == "bias_map"
    target = torch.randn(1, 1, 4, 4)
    output = target + 2.5
    metric_result = metric(target, output)
    assert metric_result.shape == (1, 4, 4)
    assert metric_result.min().item() == pytest.approx(2.5, rel=1e-5)
    assert metric_result.max().item() == pytest.approx(2.5, rel=1e-5)


def test_mean_bias():
    metric = metrics.MeanBias()
    assert metric.name == "mean_bias"
    target = torch.randn(1, 1, 4, 4)
    output = target + 2.5
    assert metric(target, output).item() == pytest.approx(2.5, rel=1e-5)


def test_mean_bias_consolidate():
    metric = metrics.MeanBias()
    target = torch.ones(2, 1, 4, 4)
    output = target + 2.5  # initial bias of 2.5, batch size 2
    metric_result = metric(target, output)
    config = MeanBiasConfig()
    assert config.unique_string() == "mean_bias"
    key = config.unique_string("tas")
    assert key == "tas/mean_bias"
    running_metrics: metrics.RunningMetrics = metrics.RunningMetrics()
    metrics.running_consolidation(running_metrics, {key: metric_result}, {key: config}, batch_size=2)
    assert running_metrics.running_metrics[key][0].item() == pytest.approx(5.0, rel=1e-5)
    assert running_metrics.running_metrics[key][1] == 2
    output = target + 7.5  # next batch has bias of 7.5, mean bias is now 5.0
    metric_result = metric(target, output)
    metrics.running_consolidation(running_metrics, {key: metric_result}, {key: config}, batch_size=2)
    assert running_metrics.running_metrics[key][0].item() == pytest.approx(20.0, rel=1e-5)
    assert running_metrics.running_metrics[key][1] == 4
    consolidate_result = metrics.consolidation(running_metrics, {key: config})
    assert consolidate_result[key] == pytest.approx(5.0, rel=1e-5)


def test_temporal_quantile_bias():
    metric = metrics.TemporalQuantileBias(reservoir_size=100, quantile=0.95)
    assert metric.name == "temporal_quantile_bias"
    target = torch.tensor(np.arange(128 * 3 * 2 * 2).reshape(128, 3, 2, 2), dtype=torch.float32)
    output = target + 10.0  # output bias of 10.0 everywhere
    target_batch, output_batch = metric(target, output)
    torch.testing.assert_close(target_batch, target)
    torch.testing.assert_close(output_batch, output)


def test_temporal_quantile_bias_consolidate():
    metric = metrics.TemporalQuantileBias(reservoir_size=100, quantile=0.95)
    target = torch.tensor(np.arange(128 * 3 * 2 * 2).reshape(128, 3, 2, 2), dtype=torch.float32)
    output = target + 10.0  # output bias of 10.0 everywhere
    metric_results = metric(target, output)
    config = TemporalQuantileBiasConfig(reservoir_size=100, quantile=0.95)
    assert config.unique_string() == "temporal_quantile_bias_reservoir_size_100_quantile_0p95"
    key = config.unique_string("pr")
    assert key == "pr/temporal_quantile_bias_reservoir_size_100_quantile_0p95"
    running_metrics: metrics.RunningMetrics = metrics.RunningMetrics()
    metrics.running_consolidation(running_metrics, {key: metric_results}, {key: config}, batch_size=target.shape[0])
    assert len(running_metrics.running_metrics[key]) == 2  # (value, weight)
    assert len(running_metrics.running_metrics[key][0]) == 2  # (SampleReservoir, SampleReservoir)
    assert isinstance(running_metrics.running_metrics[key][0][0], SampleReservoir)
    assert isinstance(running_metrics.running_metrics[key][0][1], SampleReservoir)
    assert isinstance(running_metrics.running_metrics[key][0][0].reservoir, torch.Tensor)
    assert running_metrics.running_metrics[key][0][0].n_seen == 128
    torch.testing.assert_close(
        torch.quantile(running_metrics.running_metrics[key][0][0].samples, dim=0, q=0.5)[0, 0, 0],
        torch.tensor(750.0),
        rtol=1e-2,
        atol=1.0,
    )
    torch.testing.assert_close(
        torch.quantile(running_metrics.running_metrics[key][0][0].samples, dim=0, q=0.95)[0, 0, 0],
        torch.tensor(1428.0),
        rtol=1e-2,
        atol=1.0,
    )
    target = target + 100.0
    output = target + 10.0
    metric_results = metric(target, output)
    metrics.running_consolidation(running_metrics, {key: metric_results}, {key: config}, batch_size=target.shape[0])
    torch.testing.assert_close(
        torch.quantile(running_metrics.running_metrics[key][0][0].samples, dim=0, q=0.5)[0, 0, 0],
        torch.tensor(762.0),
        rtol=1e-2,
        atol=1.0,
    )
    torch.testing.assert_close(
        torch.quantile(running_metrics.running_metrics[key][0][0].samples, dim=0, q=0.95)[0, 0, 0],
        torch.tensor(1457.7999),
        rtol=1e-2,
        atol=1.0,
    )
    assert running_metrics.running_metrics[key][1] == 1.0
    consolidate_result = metrics.consolidation(running_metrics, {key: config})
    result = consolidate_result[key]
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result[0], torch.tensor(10.0), rtol=1e-2, atol=1e-1)


def test_temporal_quantile_estimate_bias_map():
    metric = metrics.TemporalQuantileBiasMap(reservoir_size=100, quantile=0.95)
    assert metric.name == "temporal_quantile_bias_map"
    target = torch.tensor(np.arange(128 * 3 * 2 * 2).reshape(128, 3, 2, 2), dtype=torch.float32)
    output = target + 10.0  # output bias of 10.0 everywhere
    target_batch, output_batch = metric(target, output)
    torch.testing.assert_close(target_batch, target)
    torch.testing.assert_close(output_batch, output)


def test_temporal_quantile_estimate_bias_map_consolidate():
    metric = metrics.TemporalQuantileBiasMap(reservoir_size=100, quantile=0.95)
    assert metric.name == "temporal_quantile_bias_map"
    target = torch.tensor(np.arange(128 * 3 * 2 * 2).reshape(128, 3, 2, 2), dtype=torch.float32)
    output = target + 10.0  # output bias of 10.0 everywhere
    metric_results = metric(target, output)
    config = TemporalQuantileBiasMapConfig(reservoir_size=100, quantile=0.95)
    assert config.unique_string() == "temporal_quantile_bias_map_reservoir_size_100_quantile_0p95"
    key = config.unique_string("pr")
    assert key == "pr/temporal_quantile_bias_map_reservoir_size_100_quantile_0p95"
    running_metrics: metrics.RunningMetrics = metrics.RunningMetrics()
    metrics.running_consolidation(running_metrics, {key: metric_results}, {key: config}, batch_size=target.shape[0])
    assert len(running_metrics.running_metrics[key]) == 2  # (value, weight)
    assert len(running_metrics.running_metrics[key][0]) == 2  # (SampleReservoir, SampleReservoir)
    assert isinstance(running_metrics.running_metrics[key][0][0], SampleReservoir)
    assert isinstance(running_metrics.running_metrics[key][0][1], SampleReservoir)
    assert isinstance(running_metrics.running_metrics[key][0][0].reservoir, torch.Tensor)
    assert running_metrics.running_metrics[key][0][0].n_seen == 128
    torch.testing.assert_close(
        torch.quantile(running_metrics.running_metrics[key][0][0].samples, dim=0, q=0.5)[0, 0, 0],
        torch.tensor(750.0),
        rtol=1e-2,
        atol=1.0,
    )
    torch.testing.assert_close(
        torch.quantile(running_metrics.running_metrics[key][0][0].samples, dim=0, q=0.95)[0, 0, 0],
        torch.tensor(1428.0),
        rtol=1e-2,
        atol=1.0,
    )
    assert running_metrics.running_metrics[key][1] == 1.0  # weight remains 1.0 for tdigest_quantile
    target = target + 100.0
    output = target + 10.0
    metric_results = metric(target, output)
    metrics.running_consolidation(running_metrics, {key: metric_results}, {key: config}, batch_size=target.shape[0])
    torch.testing.assert_close(
        torch.quantile(running_metrics.running_metrics[key][0][0].samples, dim=0, q=0.5)[0, 0, 0],
        torch.tensor(762.0),
        rtol=1e-2,
        atol=1.0,
    )
    torch.testing.assert_close(
        torch.quantile(running_metrics.running_metrics[key][0][0].samples, dim=0, q=0.95)[0, 0, 0],
        torch.tensor(1457.7999),
        rtol=1e-2,
        atol=1.0,
    )
    assert running_metrics.running_metrics[key][1] == 1.0
    consolidate_result = metrics.consolidation(running_metrics, {key: config})
    result = consolidate_result[key]
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result[0, 0, 0], torch.tensor(10.0), rtol=1e-2, atol=1e-1)


def test_build_metrics_cache():
    config = RMSEConfig()
    metric_obj_1 = metrics._build_metric(config)  # in this case config is already hashable
    assert isinstance(metric_obj_1, metrics.RMSE)
    metric_obj_2 = metrics._build_metric(config.to_key())
    assert metric_obj_1 is metric_obj_2  # Cached instance should be returned


def test_build_metrics_no_cache():
    config = CCCConfig()
    metric_obj_1 = metrics._build_metric(config.to_key())
    assert isinstance(metric_obj_1, metrics.CCC)
    config = CCCConfig(eps=1e-8)
    metric_obj_2 = metrics._build_metric(config.to_key())
    assert metric_obj_1 is metric_obj_2
    config = CCCConfig(eps=1e-7)
    metric_obj_3 = metrics._build_metric(config.to_key())
    assert metric_obj_1 is not metric_obj_3


def test_build_metrics():
    config_1 = CCCConfig()
    config_2 = CCCConfig(eps=1e-7)
    list_of_metrics_dict = metrics.build_metrics([config_1, config_2])
    assert len(list_of_metrics_dict) == 2
    assert list(list_of_metrics_dict.keys())[0] is not config_1  # A Copy was returned by to_key()
    assert list(list_of_metrics_dict.keys())[0] == config_1
    for v in list_of_metrics_dict.values():
        assert isinstance(v, metrics.CCC)


def test_denormalize_crcm_matches_inverse_normalize() -> None:
    for variable_names in (["tas"], ["pr"], ["tas", "pr"]):
        data = torch.rand(2, len(variable_names), 3, 3, dtype=torch.float64) * 2 - 1
        result = metrics.denormalize_crcm(data, variable_names)
        for i, name in enumerate(variable_names):
            variable = crcm_variables[name]
            assert variable.normalize_min is not None and variable.normalize_max is not None
            expected = inverse_normalize(
                data[:, i].numpy(),
                known_min=variable.normalize_min,
                known_max=variable.normalize_max,
                log_normalize=variable.log_normalize,
                log_offset=variable.normalize_log_offset,
            )
            assert result[:, i].numpy() == pytest.approx(expected)


def test_denormalize_crcm_tas_range():
    result = metrics.denormalize_crcm(torch.tensor([[[[-1.0, 0.0, 1.0]]]]), ["tas"])
    tas = crcm_variables["tas"]
    assert tas.normalize_min is not None and tas.normalize_max is not None
    middle = (tas.normalize_min + tas.normalize_max) / 2
    assert result.flatten().tolist() == pytest.approx([tas.normalize_min, middle, tas.normalize_max])


def test_denormalize_crcm_celsius_only_converts_to_kelvin():
    data = torch.tensor([[[[0.0, 10.0]], [[-1.0, 1.0]]]], dtype=torch.float64)
    result = metrics.denormalize_crcm(data, ["tas", "uas"], {"tas": "celsius"})
    assert result[0, 0].flatten().tolist() == pytest.approx([273.15, 283.15])
    uas = crcm_variables["uas"]
    assert result[0, 1].flatten().tolist() == pytest.approx([uas.normalize_min, uas.normalize_max])


def test_denormalize_crcm_mm_per_day_converts_back_to_flux():
    data = torch.tensor([[[[0.0, 86.4]], [[-1.0, 1.0]]]], dtype=torch.float64)
    result = metrics.denormalize_crcm(data, ["pr", "tas"], {"pr": "mm_per_day"})
    assert result[0, 0].flatten().tolist() == pytest.approx([0.0, 1e-3])


def test_unit_only_conversions_round_trip():
    flux = np.array([0.0, 5.66e-5, 2.5e-2])
    assert to_target_units(flux, "mm_per_day") == pytest.approx([0.0, 4.89024, 2160.0])
    assert from_target_units(to_target_units(flux, "mm_per_day"), "mm_per_day") == pytest.approx(flux)
    assert to_target_units(np.array([273.15]), "celsius") == pytest.approx([0.0])


def test_z_score_standardizes_tas_with_mean_and_std():
    mean, std = 281.2607299514155, 16.424750621488606
    kelvin = np.array([mean, mean + std, mean - 2 * std])
    assert to_target_units(kelvin, "z_score") == pytest.approx([0.0, 1.0, -2.0])
    assert from_target_units(to_target_units(kelvin, "z_score"), "z_score") == pytest.approx(kelvin)
    data = torch.tensor([[[[0.0, 1.0]]]], dtype=torch.float64)
    result = metrics.denormalize_crcm(data, ["tas"], {"tas": "z_score"})
    assert result.flatten().tolist() == pytest.approx([mean, mean + std])


def test_check_target_normalization_validates_variable_and_units():
    check_target_normalization({"tas": "z_score", "pr": "mm_per_day"})
    check_target_normalization({"tas": "celsius"})
    with pytest.raises(ValueError, match="only available for tas"):
        check_target_normalization({"pr": "z_score"})
    with pytest.raises(ValueError, match="kg m-2 s-1"):
        check_target_normalization({"tas": "mm_per_day"})
    with pytest.raises(ValueError, match="requires K"):
        check_target_normalization({"pr": "celsius"})
    with pytest.raises(ValueError, match="unknown CRCM variable"):
        check_target_normalization({"xyz": "celsius"})
    with pytest.raises(ValueError, match="Unknown target normalization"):
        check_target_normalization({"tas": "bad"})


class TestSampleReservoirReducer:
    def test_accumulate_none(self):
        reducer = metrics.SampleReservoirReducer(reservoir_size=100)
        target = torch.ones((128, 3, 2, 2), dtype=torch.float32)
        output = torch.ones((128, 3, 2, 2), dtype=torch.float32)
        result, weight = reducer.accumulate(
            None, batch_value=(target, output), batch_size=-1
        )  # batch size is ignored here
        assert len(result) == 2
        assert isinstance(result[0], SampleReservoir)
        assert isinstance(result[1], SampleReservoir)
        assert result[0].reservoir.shape == (100, 3, 2, 2)
        assert weight == 1.0

    def test_accumulate_2nd(self):
        reducer = metrics.SampleReservoirReducer(reservoir_size=100)
        target = torch.ones((128, 3, 2, 2), dtype=torch.float32)
        output = torch.ones((128, 3, 2, 2), dtype=torch.float32)
        reducer_state = reducer.accumulate(
            None, batch_value=(target, output), batch_size=-1
        )  # batch size is ignored here
        target = torch.ones((128, 3, 2, 2), dtype=torch.float32) * 2.0
        output = torch.ones((128, 3, 2, 2), dtype=torch.float32) * 2.0
        result, weight = reducer.accumulate(
            reducer_state, batch_value=(target, output), batch_size=-1
        )  # batch size is ignored here
        assert len(result) == 2
        assert isinstance(result[0], SampleReservoir)
        assert isinstance(result[1], SampleReservoir)
        assert result[0].n_seen == 256
        torch.testing.assert_close(result[0].samples.mean(), torch.tensor(1.5), rtol=1e-2, atol=1e-2)
        assert weight == 1.0

    def test_finalize(self):
        reducer = metrics.SampleReservoirReducer(reservoir_size=100)
        target = torch.ones((128, 3, 2, 2), dtype=torch.float32)
        output = torch.ones((128, 3, 2, 2), dtype=torch.float32)
        reducer_state = reducer.accumulate(
            None, batch_value=(target, output), batch_size=-1
        )  # batch size is ignored here
        result = reducer.finalize(reducer_state)
        assert isinstance(result[0], SampleReservoir)
        assert isinstance(result[1], SampleReservoir)


def test_sample_reservoire_quantile_bias_map_reducer():
    reducer = metrics.SampleReservoirQuantileBiasMapReducer(reservoir_size=100, quantile=0.95)
    target = torch.arange(128).view(128, 1, 1, 1).expand(128, 3, 2, 2)
    target = target.to(dtype=torch.float32)
    output = torch.arange(128).view(128, 1, 1, 1).expand(128, 3, 2, 2) + 10
    output = output.to(dtype=torch.float32)
    reducer_state = reducer.accumulate(None, batch_value=(target, output), batch_size=-1)  # batch size is ignored here
    result = reducer.finalize(reducer_state)
    assert isinstance(result, torch.Tensor)
    assert result.shape == (3, 2, 2)
    torch.testing.assert_close(result, torch.ones((3, 2, 2), dtype=torch.float32) * 10, rtol=1e-2, atol=1e-2)


def test_sample_reservoire_quantile_bias_reducer():
    reducer = metrics.SampleReservoirQuantileBiasReducer(reservoir_size=100, quantile=0.95)
    target = torch.arange(128).view(128, 1, 1, 1).expand(128, 3, 2, 2)
    target = target.to(dtype=torch.float32)
    output = torch.arange(128).view(128, 1, 1, 1).expand(128, 3, 2, 2) + 10
    output = output.to(dtype=torch.float32)
    reducer_state = reducer.accumulate(None, batch_value=(target, output), batch_size=-1)  # batch size is ignored here
    result = reducer.finalize(reducer_state)
    assert isinstance(result, torch.Tensor)
    assert result.shape == (3,)
    torch.testing.assert_close(result, torch.ones((3,), dtype=torch.float32) * 10, rtol=1e-2, atol=1e-2)


def test_sample_reservoir_distribution_reducer():
    reducer = metrics.SampleReservoirDistributionReducer(reservoir_size=100)
    target = torch.arange(128).view(128, 1, 1, 1).expand(128, 3, 2, 2)
    target = target.to(dtype=torch.float32)
    output = torch.arange(128).view(128, 1, 1, 1).expand(128, 3, 2, 2) + 10
    output = output.to(dtype=torch.float32)
    reducer_state = reducer.accumulate(None, batch_value=(target, output), batch_size=-1)  # batch size is ignored here
    result = reducer.finalize(reducer_state)
    assert isinstance(result, torch.Tensor)
    assert result.shape == (3, 2, 400)


def test_temporal_power_spectrum_end_to_end():
    nb_of_days = 60
    days = torch.arange(nb_of_days, dtype=torch.float32)
    target_series = 280.0 + torch.sin(2 * torch.pi * days / 20.0)
    output_series = 280.0 + torch.sin(2 * torch.pi * days / 10.0)
    target = target_series[:, None, None, None].expand(nb_of_days, 1, 16, 16).clone()
    output = output_series[:, None, None, None].expand(nb_of_days, 1, 16, 16).clone()

    config = TemporalPowerSpectrumConfig(stride=4, plot=BasePlotConfig(figure_type="power_spectrum"))
    key = config.unique_string("tas")
    metric = metrics.build_metrics([config])[config.to_key()]
    configs = {key: config}
    running = metrics.RunningMetrics()
    start = 0
    for batch_size in (25, 25, 10):
        stop = start + batch_size
        batch_metrics = metrics.per_variable_metrics(config, metric(target[start:stop], output[start:stop]), ["tas"])
        metrics.running_consolidation(running, batch_metrics, configs, batch_size=batch_size)
        start = stop
    spectrum = metrics.consolidation(running, configs)[key]

    assert isinstance(spectrum, torch.Tensor)
    assert spectrum.shape == (nb_of_days // 2, 3)
    frequency = spectrum[:, 0]
    target_peak = frequency[spectrum[:, 1].argmax()].item()
    output_peak = frequency[spectrum[:, 2].argmax()].item()
    assert target_peak == pytest.approx(1 / 20)
    assert output_peak == pytest.approx(1 / 10)

    figure = figure_dispatcher(figure_type="power_spectrum", data=spectrum.numpy(), title=key)
    assert len(figure.axes[0].get_legend().get_texts()) == 2
    plt.close(figure)


def test_unique_string_joins_tuples():
    config = BaseMetricConfig.model_validate(
        {"name": "temporal_power_spectrum", "box_start": [250, 250], "box_end": [329, 329], "stride": 4}
    )
    assert isinstance(config, TemporalPowerSpectrumConfig)
    assert config.box_start == (250, 250)
    unique_string = config.unique_string("tas")
    assert unique_string == "tas/temporal_power_spectrum_box_start_250_250_box_end_329_329_stride_4"
    assert TemporalPowerSpectrumConfig().unique_string() == "temporal_power_spectrum_box_start_0_0_stride_8"


def test_result_kind():
    assert BiasMapConfig.result_kind == "map"
    assert TemporalPowerSpectrumConfig.result_kind == "curves"
    assert "result_kind" not in TemporalPowerSpectrumConfig().model_dump()


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("box_start", "box_end", "stride", "expected_pixels"),
    [
        ((3, 5), (3, 5), 8, [(3, 5)]),
        ((2, 2), (5, 5), 2, [(2, 2), (2, 4), (4, 2), (4, 4)]),
        ((0, 0), None, 4, [(0, 0), (0, 4), (4, 0), (4, 4)]),
    ],
)
def test_temporal_power_spectrum_box_selection(
    box_start: tuple[int, int],
    box_end: tuple[int, int] | None,
    stride: int,
    expected_pixels: list[tuple[int, int]],
) -> None:
    # Pixel (i, j) holds the value 10 * i + j, the prediction is its negative.
    rows = torch.arange(8, dtype=torch.float32)[:, None]
    columns = torch.arange(8, dtype=torch.float32)[None, :]
    image = 10 * rows + columns
    target = image.expand(3, 2, 8, 8).clone()
    output = -target
    metric = metrics.TemporalPowerSpectrum(box_start=box_start, box_end=box_end, stride=stride)

    series = metric(target, output)

    expected_values = torch.tensor([10.0 * i + j for i, j in expected_pixels])
    assert series.shape == (2, 3, len(expected_pixels), 2)
    torch.testing.assert_close(series[1, 0, :, 0], expected_values)
    torch.testing.assert_close(series[1, 0, :, 1], -expected_values)


def test_power_spectrum_reducer_uneven_batches_match_one_batch() -> None:
    generator = torch.Generator().manual_seed(0)
    series = torch.randn(37, 5, 2, generator=generator)
    reducer = metrics.PowerSpectrumReducer()

    state = None
    for chunk in series.split([10, 20, 7]):
        state = reducer.accumulate(state, chunk, batch_size=chunk.shape[0])
    assert state is not None
    spectrum = reducer.finalize(state)

    one_batch_state = reducer.accumulate(None, series, batch_size=37)
    torch.testing.assert_close(spectrum, reducer.finalize(one_batch_state))
    torch.testing.assert_close(spectrum, metrics.mean_power_spectrum(series=series))
    assert spectrum.shape == (18, 3)
    torch.testing.assert_close(spectrum[:, 0], torch.arange(1, 19, dtype=torch.float32) / 37)


@pytest.mark.parametrize("axis", [-1, -2])  # type: ignore[untyped-decorator]
def test_radial_power_spectrum_plane_wave_peaks_at_its_wavenumber(axis: int) -> None:
    size = 64
    grid_spacing_km = 12.2
    cycles_per_tile = 8
    positions = torch.arange(size, dtype=torch.float32)
    wave = torch.sin(2 * torch.pi * cycles_per_tile * positions / size)
    field = wave[None, :].expand(size, size)
    if axis == -2:
        field = field.T

    wavenumbers, psd = metrics.radial_power_spectrum(fields=field, grid_spacing_km=grid_spacing_km)

    expected_wavenumber = cycles_per_tile / (size * grid_spacing_km)
    assert wavenumbers.shape == (size // 2,)
    assert psd.shape == (size // 2,)
    assert wavenumbers[psd.argmax()].item() == pytest.approx(expected_wavenumber)


def test_radial_power_spectrum_non_square_field() -> None:
    ny, nx = 32, 64
    grid_spacing_km = 10.0
    cycles_per_tile = 16
    positions = torch.arange(nx, dtype=torch.float32)
    wave = torch.sin(2 * torch.pi * cycles_per_tile * positions / nx)
    fields = wave.expand(3, ny, nx)

    wavenumbers, psd = metrics.radial_power_spectrum(fields=fields, grid_spacing_km=grid_spacing_km)

    assert wavenumbers.shape == (min(ny, nx) // 2,)
    assert psd.shape == (3, min(ny, nx) // 2)
    expected_wavenumber = cycles_per_tile / (nx * grid_spacing_km)
    assert wavenumbers[psd[0].argmax()].item() == pytest.approx(expected_wavenumber)
    assert wavenumbers[0].item() == pytest.approx(1 / (min(ny, nx) * grid_spacing_km))


def test_radial_power_spectrum_white_noise_level() -> None:
    std = 2.0
    grid_spacing_km = 12.2
    generator = torch.Generator().manual_seed(0)
    fields = std * torch.randn(200, 64, 64, generator=generator, dtype=torch.float64)

    _, psd = metrics.radial_power_spectrum(fields=fields, grid_spacing_km=grid_spacing_km)

    mean_psd = psd.mean(dim=0)
    expected_level = std**2 * grid_spacing_km**2
    # Bin 1 is excluded: removing the mean of a windowed field takes some power out of the lowest wavenumbers.
    assert mean_psd[1:].mean().item() == pytest.approx(expected_level, rel=0.02)
    assert torch.allclose(mean_psd[1:], torch.full_like(mean_psd[1:], expected_level), rtol=0.1)


def test_spatial_power_spectrum_end_to_end() -> None:
    nb_of_days = 7
    size = 64
    positions = torch.arange(size, dtype=torch.float32)
    target_wave = torch.sin(2 * torch.pi * 8 * positions / size)
    output_wave = torch.sin(2 * torch.pi * 4 * positions / size)
    target = 280.0 + target_wave.expand(nb_of_days, 2, size, size).clone()
    output = 280.0 + output_wave.expand(nb_of_days, 2, size, size).clone()

    config = SpatialPowerSpectrumConfig(plot=BasePlotConfig(figure_type="power_spectrum"))
    keys = [config.unique_string(variable) for variable in ("tas", "pr")]
    metric = metrics.build_metrics([config])[config.to_key()]
    configs = dict.fromkeys(keys, config)
    running = metrics.RunningMetrics()
    start = 0
    for batch_size in (3, 3, 1):
        stop = start + batch_size
        values = metric(target[start:stop], output[start:stop])
        batch_metrics = metrics.per_variable_metrics(config, values, ["tas", "pr"])
        metrics.running_consolidation(running, batch_metrics, configs, batch_size=batch_size)
        start = stop
    results = metrics.consolidation(running, configs)

    assert keys[0] == "tas/spatial_power_spectrum_box_start_0_0_grid_spacing_km_12p2"
    for key in keys:
        spectrum = results[key]
        assert isinstance(spectrum, torch.Tensor)
        assert spectrum.shape == (size // 2, 3)
        wavenumber = spectrum[:, 0]
        assert wavenumber[spectrum[:, 1].argmax()].item() == pytest.approx(8 / (size * 12.2))
        assert wavenumber[spectrum[:, 2].argmax()].item() == pytest.approx(4 / (size * 12.2))


def test_spatial_power_spectrum_blurred_prediction_loses_small_scales() -> None:
    generator = torch.Generator().manual_seed(0)
    target = torch.randn(4, 1, 64, 64, generator=generator)
    coarse = torch.nn.functional.avg_pool2d(target, kernel_size=4)
    output = torch.nn.functional.interpolate(coarse, scale_factor=4, mode="bilinear")
    metric = metrics.SpatialPowerSpectrum()

    spectrum = metric(target, output)[0]

    ratio = spectrum[:, 2] / spectrum[:, 1]
    assert (ratio[-8:] < 0.2).all()
    assert ratio[:2].min() > 0.5


def test_spatial_power_spectrum_box_selection() -> None:
    generator = torch.Generator().manual_seed(0)
    target = torch.randn(3, 2, 20, 24, generator=generator)
    output = 2 * target
    metric = metrics.SpatialPowerSpectrum(box_start=(2, 3), box_end=(9, 18), grid_spacing_km=5.0)

    spectrum = metric(target, output)

    wavenumbers, psd = metrics.radial_power_spectrum(fields=target[:, :, 2:10, 3:19], grid_spacing_km=5.0)
    assert spectrum.shape == (2, 4, 3)
    torch.testing.assert_close(spectrum[1, :, 0], wavenumbers)
    torch.testing.assert_close(spectrum[1, :, 1], psd[:, 1].mean(dim=0))
    torch.testing.assert_close(spectrum[1, :, 2], 4 * psd[:, 1].mean(dim=0))


@pytest.mark.parametrize(  # type: ignore[untyped-decorator]
    ("box_start", "box_end"),
    [((0, 0), (1, 9)), ((4, 4), (13, 6)), ((5, 5), (4, 9))],
    ids=["two_rows", "three_columns", "end_before_start"],
)
def test_spatial_power_spectrum_config_rejects_boxes_narrower_than_4_pixels(
    box_start: tuple[int, int], box_end: tuple[int, int]
) -> None:
    # A symmetric Hann window of 2 pixels is all zeros, so the spectrum would be NaN.
    with pytest.raises(ValueError, match="at least 4 pixels"):
        SpatialPowerSpectrumConfig(box_start=box_start, box_end=box_end)


def test_spatial_power_spectrum_variables_filter() -> None:
    config = SpatialPowerSpectrumConfig(variables=("pr",))
    values = torch.zeros(2, 4, 3)

    batch_metrics = metrics.per_variable_metrics(config, values, ["tas", "pr"])

    assert list(batch_metrics) == ["pr/spatial_power_spectrum_box_start_0_0_grid_spacing_km_12p2"]
    assert SpatialPowerSpectrumConfig.result_kind == "curves"


class TestProcessBatchMetric:
    def test_process_batch_metric(self):
        local_metrics: dict[str, Any] = {}
        _ = metrics.process_batch_metric(
            local_metrics,
            MeanBiasConfig(),
            metrics.MeanBias(),
            metric_kwargs={
                "target_data": torch.full((4, 2, 8, 8), fill_value=2.0, dtype=torch.float32),
                "output": torch.full((4, 2, 8, 8), fill_value=1.0, dtype=torch.float32),
            },
            variable_names=["tas", "pr"],
        )
        assert "tas/mean_bias" in local_metrics
        assert "pr/mean_bias" in local_metrics
        assert local_metrics["tas/mean_bias"] == -1.0
        assert local_metrics["pr/mean_bias"] == -1.0

    def test_process_batch_metric_shared_name(self):
        local_metrics: dict[str, Any] = {}
        metric_config_mapping: dict[str, BaseMetricConfig] = {}
        _ = metrics.process_batch_metric(
            local_metrics,
            SpatioTemporalDistributionConfig(reservoir_size=1000),
            metrics.SpatioTemporalDistribution(reservoir_size=1000),
            metric_kwargs={
                "target_data": torch.full((4, 2, 8, 8), fill_value=2.0, dtype=torch.float32),
                "output": torch.full((4, 2, 8, 8), fill_value=1.0, dtype=torch.float32),
            },
            variable_names=["tas", "pr"],
            metric_config_mapping=metric_config_mapping,
        )
        assert local_metrics["_reservoir_1000"][0].shape == (4, 2, 8, 8)
        assert local_metrics["_reservoir_1000"][1].shape == (4, 2, 8, 8)
        assert isinstance(metric_config_mapping["_reservoir_1000"], SpatioTemporalDistributionConfig)

    def test_process_batch_metric_skip_shared_name(self):
        local_metrics: dict[str, Any] = {}
        _ = metrics.process_batch_metric(
            local_metrics,
            SpatioTemporalDistributionConfig(reservoir_size=1000),
            metrics.SpatioTemporalDistribution(reservoir_size=1000),
            metric_kwargs={
                "target_data": torch.full((4, 2, 8, 8), fill_value=2.0, dtype=torch.float32),
                "output": torch.full((4, 2, 8, 8), fill_value=1.0, dtype=torch.float32),
            },
            variable_names=["tas", "pr"],
        )
        result = metrics.process_batch_metric(
            local_metrics,
            TemporalQuantileBiasConfig(reservoir_size=1000, quantile=0.75),
            metrics.TemporalQuantileBias(reservoir_size=1000, quantile=0.75),
            metric_kwargs={
                "target_data": torch.full((4, 2, 8, 8), fill_value=2.0, dtype=torch.float32),
                "output": torch.full((4, 2, 8, 8), fill_value=1.0, dtype=torch.float32),
            },
            variable_names=["tas", "pr"],
        )
        assert result is False

    def test_process_batch_metric_individual_unallowed_per_batch_evaluation(self):
        # Creating an hypothetical case for now
        DummyConfig = create_model(  # noqa: N806
            "DummyConfig",
            __base__=BaseMetricConfig,
            name=(Literal["dummy"], "dummy"),
        )

        class DummyMetric(metrics.Metric):
            name = "dummy"
            allow_per_batch_evaluation = False

            def __call__(self, target_data, output):
                pass

        local_metrics: dict[str, Any] = {}
        _ = metrics.process_batch_metric(
            local_metrics,
            DummyConfig(),
            DummyMetric(),
            metric_kwargs={
                "target_data": torch.full((4, 2, 8, 8), fill_value=2.0, dtype=torch.float32),
                "output": torch.full((4, 2, 8, 8), fill_value=1.0, dtype=torch.float32),
            },
            variable_names=["tas", "pr"],
        )
        assert "dummy" in local_metrics
