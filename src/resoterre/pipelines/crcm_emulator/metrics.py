"""
Metrics of the CRCM emulator.

Notes
-----
Adding new metrics:

1. Define a class inheriting from ``Metric`` and give it a unique ``name``.
2. Implement ``__call__`` to compute the batch value or aggregator.
    Default behavior should return a tensor with variables on the first axis.
    Trailing dimensions can be preserved for map-valued metrics.
3. Set the ``reducer`` strategy. ``Metric`` defaults to ``SampleMeanReducer``. Reuse an existing reducer or implement
    the ``MetricReducer`` protocol's ``accumulate`` and ``finalize`` methods for custom behavior. Reducers can also
    compose existing behavior, for example annualizing a map before computing a spatial RMSE.
4. Add metric tests in ``test_metrics.py``.
5. Add the class to ``AVAILABLE_METRICS`` so it can be selected by name.
6. For integration with configurations, create a ``BaseMetricConfig`` subclass in a config module.
    If the metric config defines a new figure type, add it to the dispatcher in ``plots/utils.py``.

Instances are shared: keep metric and reducer configuration unchanged after construction,
and keep accumulation state external.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from functools import cache
from itertools import chain
from typing import Any, Protocol

import numpy as np
import torch

from resoterre.config import BaseMetricConfig
from resoterre.data_management.data_io import SampleReservoir
from resoterre.datasets.crcm.crcm_variables import crcm_variables, from_target_units, is_unit_only_normalization
from resoterre.pipelines.crcm_emulator.losses import LOSS_METRIC_NAMES


# Losses are averaged over samples, so batches are weighted by their size (the last one can be partial).


def denormalize_crcm(
    data: torch.Tensor, variable_names: list[str], target_normalization: Mapping[str, str] | None = None
) -> torch.Tensor:
    """
    Convert normalized CRCM data back to physical units, channel by channel.

    This is the torch counterpart of ``resoterre.ml.data_loader_utils.inverse_normalize`` (range (-1, 1)), so that it
    works on any device.

    Parameters
    ----------
    data : torch.Tensor
        Normalized data, of shape (batch, variables, ...).
    variable_names : list[str]
        Names of the CRCM variables, in channel order.
    target_normalization : Mapping[str, str], optional
        Normalization of each CRCM variable (``"min_max"`` if not listed). Variables with a unit-only normalization
        (``"celsius"``, ``"mm_per_day"`` or ``"z_score"``) are converted back to the units of the CRCM files.

    Returns
    -------
    torch.Tensor
        Data in physical units, same shape as ``data``.

    Raises
    ------
    ValueError
        If a variable lacks the parameters used to normalize it.
    """
    channels = []
    for i, variable_name in enumerate(variable_names):
        variable = crcm_variables[variable_name]
        mode = None if target_normalization is None else target_normalization.get(variable_name)
        if mode is not None and is_unit_only_normalization(mode):
            channels.append(from_target_units(data[:, i], mode))
            continue
        if variable.normalize_min is None or variable.normalize_max is None:
            raise ValueError(f"Variable {variable_name} has no normalize_min and normalize_max.")
        channel = (data[:, i] + 1.0) / 2.0
        if variable.log_normalize:
            if variable.normalize_log_offset is None:
                raise ValueError(f"Variable {variable_name} is log normalized but has no normalize_log_offset.")
            log_range = math.log(variable.normalize_max - variable.normalize_min + variable.normalize_log_offset)
            log_min = math.log(variable.normalize_log_offset)
            channel = torch.exp(channel * (log_range - log_min) + log_min)
            channel = channel - variable.normalize_log_offset + variable.normalize_min
        else:
            channel = channel * (variable.normalize_max - variable.normalize_min) + variable.normalize_min
        channels.append(channel)
    return torch.stack(channels, dim=1)


def per_image_and_variable(data: torch.Tensor) -> torch.Tensor:
    """
    Flatten the spatial dimensions, to compute a metric on each image of each variable.

    Parameters
    ----------
    data : torch.Tensor
        Batch of images, of shape (batch, variables, ...).

    Returns
    -------
    torch.Tensor
        Float tensor of shape (batch, variables, number of pixels).
    """
    return data.reshape(data.size(0), data.size(1), -1).float()


def metrics_to_floats(metrics: dict[str, torch.Tensor]) -> dict[str, float]:
    """
    Convert scalar metric tensors to Python floats with a single device transfer.

    Parameters
    ----------
    metrics : dict[str, torch.Tensor]
        Scalar tensors, possibly on the GPU.

    Returns
    -------
    dict[str, float]
        The same metrics as Python floats.
    """
    values = torch.stack([value.reshape(()).float() for value in metrics.values()]).cpu().tolist()
    return dict(zip(metrics.keys(), values, strict=True))


def per_variable_metrics(config: BaseMetricConfig, values: Any, variable_names: list[str]) -> dict[str, torch.Tensor]:
    """
    Split a metric computed for each variable into one scalar metric per variable.

    Parameters
    ----------
    config : BaseMetricConfig
        Metric configuration containing the name of the metric.
    values : Any
        Metric values with variables on the first axis. Any remaining dimensions are preserved per variable.
    variable_names : list[str]
        Names of the variables, in channel order.

    Returns
    -------
    dict[str, Any]
        Per-variable metrics, named ``<variable>/<metric>`` (e.g. ``tas/rmse``), so that Comet groups metrics by
        variable.
    """
    if isinstance(values, (float, int)):
        values = np.array([values])
    if isinstance(values, tuple):
        # Currently this only happens with (torch.Tensor, torch.Tensor).
        per_variable_dict = {}
        for item in values:
            item_dict = {
                f"{config.unique_string(variable_name)}": value
                for variable_name, value in zip(variable_names, item, strict=True)
                if not config.variables or variable_name in config.variables
            }
            for key, value in item_dict.items():
                if key not in per_variable_dict:
                    per_variable_dict[key] = [np.array(value, ndmin=1)]
                else:
                    per_variable_dict[key].append(np.array(value, ndmin=1))
        return {key: tuple(values) for key, values in per_variable_dict.items()}
    return {
        f"{config.unique_string(variable_name)}": value
        for variable_name, value in zip(variable_names, values, strict=True)
        if not config.variables or variable_name in config.variables
    }


def process_batch_metric(
    metrics: dict[str, Any],
    metric_config: BaseMetricConfig,
    metric_fn: Any,
    metric_kwargs: dict[str, torch.Tensor],
    variable_names: list[str] | None = None,
    metric_config_mapping: dict[str, BaseMetricConfig] | None = None,
) -> bool:
    """
    Process a metric for a batch.

    Parameters
    ----------
    metrics : dict[str, Any]
        Dictionary to store the computed metrics. Modified in-place by this function.
    metric_config : BaseMetricConfig
        Configuration object for the metric.
    metric_fn : Any
        Function to compute the metric.
    metric_kwargs : dict[str, torch.Tensor]
        Keyword arguments to pass to the metric function.
    variable_names : list[str], optional
        List of variable names corresponding to the metric values.
    metric_config_mapping : dict[str, BaseMetricConfig], optional
        Mapping from shared running state names to their corresponding metric configurations.

    Returns
    -------
    bool
        True if the metric was processed, False if it was skipped due to shared running state.
    """
    variable_names = variable_names or []
    allow_per_batch_evaluation = getattr(metric_fn, "allow_per_batch_evaluation", True)
    shared_name = getattr(metric_fn, "shared_running_state_name", None)
    if shared_name is not None and shared_name in metrics:
        # already computed for this shared running state, skip processing
        metrics[metric_config.unique_string()] = shared_name
        return False
    batch_metric_values = metric_fn(**metric_kwargs)
    if allow_per_batch_evaluation:
        metrics.update(per_variable_metrics(metric_config, batch_metric_values, variable_names))
    elif shared_name is not None:
        if metric_config_mapping is not None:
            metric_config_mapping[shared_name] = metric_config
        metrics[shared_name] = batch_metric_values
        # Consider creating a ConsolidationPlaceholder(shared_name) class to make this more explicit.
        metrics[metric_config.unique_string()] = shared_name  # Placeholder for consolidation
    else:
        metrics[metric_config.unique_string()] = batch_metric_values
    return True


class RunningMetrics:
    """Class to manage running metrics."""

    def __init__(self) -> None:
        self.running_metrics: dict[str, Any] = {}
        self.shared_states: dict[str, str] = {}


# (Accumulated object, Accumulated weight) stored for each metric
ReducerState = tuple[Any, float]


class MetricReducer(Protocol):
    """
    Strategy for accumulating batches and finalizing one metric result.

    Notes
    -----
    Reducer instances may be shared across metrics and evaluations. Treat their
    configuration as immutable after construction and keep all accumulation
    state in the state passed to and returned from accumulate().
    """

    def accumulate(self, state: ReducerState | None, batch_value: torch.Tensor, batch_size: int) -> ReducerState:
        """
        Add a batch value to the running state.

        Parameters
        ----------
        state : ReducerState or None
            Current accumulated value and weight, or ``None`` for the first batch.
        batch_value : torch.Tensor
            Metric value computed for this batch.
        batch_size : int
            Number of samples in the batch.

        Returns
        -------
        ReducerState
            Updated accumulated value and weight.
        """
        ...

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Convert accumulated state into the final metric value.

        Parameters
        ----------
        state : ReducerState
            Accumulated value and weight.

        Returns
        -------
        torch.Tensor
            Final metric value.
        """
        ...


class WeightedMeanReducer:
    """Accumulate weighted values and return their weighted mean."""

    def batch_weight(self, batch_size: int) -> float:
        """
        Return the weight assigned to a batch.

        Parameters
        ----------
        batch_size : int
            Number of samples in the batch.

        Returns
        -------
        float
            Weight assigned to the batch.
        """
        return 1.0

    def accumulate(self, state: ReducerState | None, batch_value: torch.Tensor, batch_size: int) -> ReducerState:
        """
        Add a weighted batch value to the accumulated state.

        Parameters
        ----------
        state : ReducerState or None
            Accumulated value and weight, or ``None`` for the first batch.
        batch_value : torch.Tensor
            Metric value computed for this batch.
        batch_size : int
            Number of samples in the batch.

        Returns
        -------
        ReducerState
            Updated weighted sum and total weight.
        """
        weight = self.batch_weight(batch_size)
        value = batch_value.float() * weight
        if state is not None:
            previous_value, previous_weight = state
            value = previous_value + value
            weight = previous_weight + weight
        return value, weight

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Divide the accumulated value by its total weight.

        Parameters
        ----------
        state : ReducerState
            Accumulated weighted sum and total weight.

        Returns
        -------
        torch.Tensor
            Weighted mean.
        """
        value, weight = state
        return value / weight


class SampleMeanReducer(WeightedMeanReducer):
    """Average batches weighted by the number of samples in each batch."""

    def batch_weight(self, batch_size: int) -> float:
        """
        Use the sample count as the batch weight.

        Parameters
        ----------
        batch_size : int
            Number of samples in the batch.

        Returns
        -------
        float
            Batch sample count as a weight.
        """
        return float(batch_size)


class BatchMeanReducer(WeightedMeanReducer):
    """Average batch values with equal weight."""


class YearlyMeanReducer(WeightedMeanReducer):
    """
    Annualize values that are already summed across the batch's daily samples.

    Parameters
    ----------
    days_per_year : float
        Number of daily samples per simulation-year.
    """

    def __init__(self, days_per_year: float = 365.2425) -> None:
        self.days_per_year = days_per_year

    def batch_weight(self, batch_size: int) -> float:
        """
        Return this batch's fraction of a simulation-year.

        Parameters
        ----------
        batch_size : int
            Number of daily samples in the batch.

        Returns
        -------
        float
            Fractional year weight for the batch.
        """
        return batch_size / self.days_per_year

    def accumulate(self, state: ReducerState | None, batch_value: torch.Tensor, batch_size: int) -> ReducerState:
        """
        Sum a batch total and accumulate its year-equivalent weight.

        Parameters
        ----------
        state : ReducerState or None
            Accumulated total and year weight, or ``None`` for the first batch.
        batch_value : torch.Tensor
            Metric values already summed over this batch's daily samples.
        batch_size : int
            Number of daily samples in the batch.

        Returns
        -------
        ReducerState
            Updated total and year-equivalent weight.
        """
        weight = self.batch_weight(batch_size)
        value = batch_value.float()
        if state is not None:
            previous_value, previous_weight = state
            value = previous_value + value
            weight += previous_weight
        return value, weight


class AnnualizedSpatialRMSEReducer(YearlyMeanReducer):
    """Takes a spatial bias map, computes yearly mean, and returns RMSE over the spatial domain."""

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Finalize the annualized map as a spatial RMSE.

        Parameters
        ----------
        state : ReducerState
            Accumulated map total and year-equivalent weight.

        Returns
        -------
        torch.Tensor
            Spatial RMSE of the annualized map.
        """
        annual_bias_map = super().finalize(state)
        return annual_bias_map.square().mean().sqrt()


class SumReducer:
    """Add batch values without normalizing the total."""

    def accumulate(self, state: ReducerState | None, batch_value: torch.Tensor, batch_size: int) -> ReducerState:
        """
        Add a batch value to the running total.

        Parameters
        ----------
        state : ReducerState or None
            Current total and placeholder weight, or ``None`` for the first batch.
        batch_value : torch.Tensor
            Metric value computed for this batch.
        batch_size : int
            Number of samples in the batch; not used by this reducer.

        Returns
        -------
        ReducerState
            Updated total and placeholder weight.
        """
        value = batch_value.float()
        if state is not None:
            previous_value, _ = state
            value = previous_value + value
        return value, 1.0

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Return the accumulated total.

        Parameters
        ----------
        state : ReducerState
            Accumulated total and placeholder weight.

        Returns
        -------
        torch.Tensor
            Sum of the batch values.
        """
        value, _ = state
        return value


class ExtremumReducer:
    """
    Track an elementwise maximum or minimum using the supplied torch operation.

    Parameters
    ----------
    operation : Callable
        Elementwise operation such as ``torch.maximum`` or ``torch.minimum``.
    """

    def __init__(self, operation: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        """
        Initialize an elementwise extremum reducer.

        Parameters
        ----------
        operation : Callable
            Elementwise operation such as ``torch.maximum`` or ``torch.minimum``.
        """
        self.operation = operation

    def accumulate(self, state: ReducerState | None, batch_value: torch.Tensor, batch_size: int) -> ReducerState:
        """
        Update the running elementwise extremum.

        Parameters
        ----------
        state : ReducerState or None
            Current extremum and placeholder weight, or ``None`` for the first batch.
        batch_value : torch.Tensor
            Metric value computed for this batch.
        batch_size : int
            Number of samples in the batch; not used by this reducer.

        Returns
        -------
        ReducerState
            Updated extremum and placeholder weight.
        """
        value = batch_value.float()
        if state is not None:
            previous_value, _ = state
            value = self.operation(previous_value, value)
        return value, 1.0

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Return the accumulated extremum.

        Parameters
        ----------
        state : ReducerState
            Accumulated extremum and placeholder weight.

        Returns
        -------
        torch.Tensor
            Elementwise maximum or minimum.
        """
        value, _ = state
        return value


class SampleReservoirReducer:
    """
    Update sample reservoir batches.

    Parameters
    ----------
    reservoir_size : int
        Maximum number of samples to store in the reservoir.
    """

    def __init__(self, reservoir_size: int):
        self.reservoir_size = reservoir_size

    def accumulate(
        self, state: ReducerState | None, batch_value: tuple[torch.Tensor, torch.Tensor], batch_size: int
    ) -> ReducerState:
        """
        Update the sample reservoir with the current batch.

        Parameters
        ----------
        state : ReducerState or None
            Current reservoirs and placeholder weight, or ``None`` for the first batch.
        batch_value : tuple[torch.Tensor, torch.Tensor]
            Target and output data for this batch.
        batch_size : int
            Number of samples in the batch; not used by this reducer.

        Returns
        -------
        ReducerState
            Updated reservoirs and placeholder weight.
        """
        if state is None:
            target_reservoir = SampleReservoir(
                (self.reservoir_size,) + batch_value[0].shape[1:], dtype=torch.float32, seed=42, device="cpu"
            )
            output_reservoir = SampleReservoir(
                (self.reservoir_size,) + batch_value[1].shape[1:], dtype=torch.float32, seed=42, device="cpu"
            )
        else:
            target_reservoir, output_reservoir = state[0]
        new_target, new_output = batch_value
        target_reservoir.update(new_target)
        output_reservoir.update(new_output)
        return (target_reservoir, output_reservoir), 1.0

    def finalize(self, state: ReducerState) -> Any:
        """
        Finalize the sample reservoir and return the stored samples.

        Parameters
        ----------
        state : ReducerState
            Current reservoirs and placeholder weight.

        Returns
        -------
        Any
            Target and output samples from the reservoir.
        """
        return state[0]


class SampleReservoirQuantileBiasMapReducer(SampleReservoirReducer):
    """
    Sample reservoir reducer for quantile bias maps.

    Parameters
    ----------
    reservoir_size : int
        Maximum number of samples to store in the reservoir.
    quantile : float
        Quantile to compute for the bias map.
    """

    def __init__(self, reservoir_size: int, quantile: float):
        super().__init__(reservoir_size)
        self.quantile = quantile

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Finalize the sample reservoir and compute the quantile bias map.

        Parameters
        ----------
        state : ReducerState
            Current reservoirs and placeholder weight.

        Returns
        -------
        torch.Tensor
            Quantile bias map computed as the difference between output and target quantiles.
        """
        target_reservoir, output_reservoir = state[0]
        target_quantile = torch.quantile(target_reservoir.samples, dim=0, q=self.quantile)
        output_quantile = torch.quantile(output_reservoir.samples, dim=0, q=self.quantile)
        return output_quantile - target_quantile


class SampleReservoirQuantileBiasReducer(SampleReservoirReducer):
    """
    Sample reservoir reducer for quantile bias.

    Parameters
    ----------
    reservoir_size : int
        Maximum number of samples to store in the reservoir.
    quantile : float
        Quantile to compute for the bias.
    """

    def __init__(self, reservoir_size: int, quantile: float):
        super().__init__(reservoir_size)
        self.quantile = quantile

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Finalize the sample reservoir and compute the quantile bias.

        Parameters
        ----------
        state : ReducerState
            Current reservoirs and placeholder weight.

        Returns
        -------
        torch.Tensor
            Quantile bias computed as the mean difference between output and target quantiles.
        """
        target_reservoir, output_reservoir = state[0]
        target_quantile = torch.quantile(target_reservoir.samples, dim=0, q=self.quantile)
        output_quantile = torch.quantile(output_reservoir.samples, dim=0, q=self.quantile)
        return (output_quantile - target_quantile).mean(dim=tuple(range(1, output_quantile.ndim)))


class SampleReservoirDistributionReducer(SampleReservoirReducer):
    """Sample reservoir reducer for target and output distributions."""

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Finalize the sample reservoir and compute the target and output distributions.

        Parameters
        ----------
        state : ReducerState
            Current reservoirs and placeholder weight.

        Returns
        -------
        torch.Tensor
            Stacked target and output distributions.
        """
        target_reservoir, output_reservoir = state[0]
        target_distribution = target_reservoir.samples.movedim(1, 0).flatten(1)
        output_distribution = output_reservoir.samples.movedim(1, 0).flatten(1)
        return torch.stack([target_distribution, output_distribution], dim=1)


def mean_power_spectrum(series: torch.Tensor) -> torch.Tensor:
    """
    Compute the temporal power spectrum of each pixel, then average the power over the pixels.

    Parameters
    ----------
    series : torch.Tensor
        Daily series of shape (time, pixels, curves), in time order.

    Returns
    -------
    torch.Tensor
        Tensor of shape (time // 2, 1 + curves): the frequency in cycles/day, then the mean power of each curve.
        The zero frequency is dropped.

    Notes
    -----
    Power is averaged, not the complex FFT, because averaging complex values cancels the phases.
    """
    anomaly = series - series.mean(dim=0)
    power = torch.fft.rfft(anomaly, dim=0).abs().square()
    mean_power = power.nanmean(dim=1)
    frequency = torch.fft.rfftfreq(series.shape[0], d=1.0, device=series.device)
    spectrum = torch.cat([frequency[:, None], mean_power], dim=1)
    # Row 0 is the zero frequency, which is zero once the mean is removed.
    return spectrum[1:]


def radial_power_spectrum(fields: torch.Tensor, grid_spacing_km: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the radially averaged spatial power spectral density of each 2D field.

    Parameters
    ----------
    fields : torch.Tensor
        Fields of shape (..., ny, nx).
    grid_spacing_km : float
        Grid spacing in km, the same along both axes.

    Returns
    -------
    wavenumbers : torch.Tensor
        Wavenumbers in cycles/km, of shape (K,), with ``K = min(ny, nx) // 2``. The zero wavenumber is dropped.
    psd : torch.Tensor
        Power spectral density in units^2 km^2, of shape (..., K).

    Notes
    -----
    The mean of each field is removed and a 2D Hann window applied before the FFT, so that the jump between opposite
    edges does not leak into the small scales. The density normalization makes white noise of variance ``s^2`` flat
    at ``s^2 * grid_spacing_km^2``, whatever the grid size. Row ``r`` (1-based) averages the 2D wavenumbers with
    ``round(|k| / dk) == r``, where ``dk = 1 / (min(ny, nx) * grid_spacing_km)``; wavenumbers beyond ``K`` (the
    corners of the 2D spectrum) are dropped.
    """
    ny, nx = fields.shape[-2:]
    nb_of_bins = min(ny, nx) // 2
    bin_width = 1.0 / (min(ny, nx) * grid_spacing_km)

    anomaly = fields - fields.mean(dim=(-2, -1), keepdim=True)
    window_y = torch.hann_window(ny, periodic=False, dtype=fields.dtype, device=fields.device)
    window_x = torch.hann_window(nx, periodic=False, dtype=fields.dtype, device=fields.device)
    window = torch.outer(window_y, window_x)
    normalization = grid_spacing_km**2 / (ny * nx * window.square().mean())
    psd_2d = torch.fft.fft2(anomaly * window).abs().square() * normalization

    wavenumber_y = torch.fft.fftfreq(ny, d=grid_spacing_km, device=fields.device)
    wavenumber_x = torch.fft.fftfreq(nx, d=grid_spacing_km, device=fields.device)
    wavenumber_2d = torch.sqrt(wavenumber_y[:, None].square() + wavenumber_x[None, :].square())
    bins = torch.round(wavenumber_2d / bin_width).long().flatten()
    # Wavenumbers beyond the last complete annulus all go to one extra bin, dropped below.
    bins = bins.clamp(max=nb_of_bins + 1)

    psd_flat = psd_2d.flatten(start_dim=-2).reshape(-1, ny * nx)
    bin_sums = torch.zeros(psd_flat.shape[0], nb_of_bins + 2, dtype=psd_flat.dtype, device=fields.device)
    bin_sums.index_add_(1, bins, psd_flat)
    bin_counts = torch.bincount(bins, minlength=nb_of_bins + 2)
    bin_means = bin_sums[:, 1 : nb_of_bins + 1] / bin_counts[1 : nb_of_bins + 1]

    psd = bin_means.reshape(*fields.shape[:-2], nb_of_bins)
    wavenumbers = torch.arange(1, nb_of_bins + 1, dtype=fields.dtype, device=fields.device) * bin_width
    return wavenumbers, psd


class PowerSpectrumReducer:
    """Keep the batches of a daily series, then compute its temporal power spectrum at the end."""

    def accumulate(self, state: ReducerState | None, batch_value: torch.Tensor, batch_size: int) -> ReducerState:
        """
        Append a batch to the kept series.

        Parameters
        ----------
        state : ReducerState or None
            List of the batches kept so far and a placeholder weight, or ``None`` for the first batch.
        batch_value : torch.Tensor
            Series of the batch, of shape (batch, pixels, curves).
        batch_size : int
            Number of samples in the batch; not used by this reducer.

        Returns
        -------
        ReducerState
            List of the batches kept so far and a placeholder weight.

        Notes
        -----
        Batches must arrive in time order, which holds for the validation and test loaders (``shuffle=False``).
        They are joined once in ``finalize`` rather than at every batch, to avoid re-copying the series.
        """
        chunks = []
        if state is not None:
            chunks = state[0]
        chunks.append(batch_value)
        return chunks, 1.0

    def finalize(self, state: ReducerState) -> torch.Tensor:
        """
        Join the batches and compute the mean power spectrum.

        Parameters
        ----------
        state : ReducerState
            List of the kept batches and a placeholder weight.

        Returns
        -------
        torch.Tensor
            Spectrum of shape (time // 2, 1 + curves), see ``mean_power_spectrum``.
        """
        # Float32 because torch.fft does not support half precision on every device.
        series = torch.cat(state[0]).float()
        return mean_power_spectrum(series=series)


BATCH_MEAN_REDUCER = BatchMeanReducer()
SAMPLE_MEAN_REDUCER = SampleMeanReducer()


class Metric(ABC):
    """
    Base class of the metrics selectable by name in the configuration.

    Attributes
    ----------
    name : str
        Name under which the metric is reported.
    allow_per_batch_evaluation : bool
        Whether the metric returns a per-batch Tensor with independent variables as first dimension.
    shared_running_state_name : str, optional
        Name of the shared running state, if applicable; otherwise None.
    reducer : MetricReducer
        Strategy used to aggregate batch values and finalize the metric.

    Notes
    -----
    Metric instances are cached and shared by name within a process. Treat
    their configuration, including their reducer, as immutable after construction.
    Calls must not retain batch data or accumulated results on the instance;
    keep accumulation state in the explicitly passed reducer state.
    """

    name: str
    allow_per_batch_evaluation: bool = True
    shared_running_state_name: str | None = None
    reducer: MetricReducer = SAMPLE_MEAN_REDUCER

    def __init__(self) -> None:
        if self.allow_per_batch_evaluation and self.shared_running_state_name is not None:
            raise NotImplementedError("Metrics with per-batch evaluation cannot have a shared running state.")

    @abstractmethod
    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> Any:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        Any
            Metric values or tracker objects with variables on the first axis; trailing dimensions are metric-specific.
            Computed on the tensors' device if they are torch tensors.
        """


class MinMetric(Metric):
    """Min metric."""

    name = "min"
    reducer = ExtremumReducer(torch.minimum)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the element-wise minimum of target and output tensors.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Element-wise minimum of the target and output tensors.
        """
        return torch.minimum(target_data, output)


class MaxMetric(Metric):
    """Max metric."""

    name = "max"
    reducer = ExtremumReducer(torch.maximum)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the element-wise maximum of target and output tensors.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Element-wise maximum of the target and output tensors.
        """
        return torch.maximum(target_data, output)


class SumMetric(Metric):
    """Sum metric."""

    name = "sum"
    reducer = SumReducer()

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the sum of target and output tensors.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Sum of the target and output tensors.
        """
        return target_data + output


class DaysAboveThresholdMap(Metric):
    """
    Per-pixel output-minus-target count of days above a temperature threshold.

    Parameters
    ----------
    threshold : float
        Temperature threshold in Kelvin.
    days_per_year : float
        Daily samples per simulation-year.

    Notes
    -----
    The batch axis contains daily samples. The result is a count-bias map per variable, annualized by the reducer.
    """

    name = "days_above_threshold_map"
    reducer_class = YearlyMeanReducer

    def __init__(self, threshold: float, days_per_year: float) -> None:
        """
        Initialize the threshold and annualization strategy.

        Parameters
        ----------
        threshold : float
            Temperature threshold in Kelvin.
        days_per_year : float
            Daily samples per simulation-year.
        """
        self.threshold = threshold
        self.reducer = self.reducer_class(days_per_year=days_per_year)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor, threshold: float | None = None) -> torch.Tensor:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.
        threshold : float or None, optional
            Explicit Kelvin threshold override. None uses the configured threshold.

        Returns
        -------
        torch.Tensor
            Signed count-bias maps, of shape (variables, height, width), computed on the tensors' device.
        """
        threshold = self.threshold if threshold is None else threshold
        target_above = (target_data > threshold).sum(dim=0)
        output_above = (output > threshold).sum(dim=0)
        return output_above - target_above


class DaysAboveThreshold(DaysAboveThresholdMap):
    """Compute the annualized spatial RMSE of daily threshold-bias maps."""

    name = "days_above_threshold"
    reducer_class = AnnualizedSpatialRMSEReducer


class MaxValueAbsoluteError(Metric):
    """
    Absolute difference between the maximum of the target and the maximum of the output.

    Notes
    -----
    Computed on each image of each variable, then averaged over the batch, which leaves one value per variable.
    """

    name = "max_value_absolute_error"

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Metric of each variable, of shape (variables,), computed on the tensors' device.
        """
        target_max = per_image_and_variable(target_data).amax(dim=-1)
        output_max = per_image_and_variable(output).amax(dim=-1)
        return (output_max - target_max).abs().mean(dim=0)


class RMSE(Metric):
    """
    Root mean squared error between the target and the output.

    Notes
    -----
    Computed on each image of each variable, then averaged over the batch, which leaves one value per variable.
    """

    name = "rmse"

    def __init__(self) -> None:
        Metric.__init__(self)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Metric of each variable, of shape (variables,), computed on the tensors' device.
        """
        squared_error = (per_image_and_variable(output) - per_image_and_variable(target_data)) ** 2
        return torch.sqrt(squared_error.mean(dim=-1)).mean(dim=0)


class BiasMap(Metric):
    """
    Bias between the target and the output.

    Notes
    -----
    Computed on each image of each variable, then averaged over the batch, which leaves one value per variable.
    """

    name = "bias_map"

    def __init__(self) -> None:
        Metric.__init__(self)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Metric of each variable, of shape (variables,), computed on the tensors' device.
        """
        return (output - target_data).mean(dim=0)


class MeanBias(Metric):
    """
    Mean bias between the target and the output.

    Notes
    -----
    Computed on each image of each variable, then averaged over the batch, which leaves one value per variable.
    """

    name = "mean_bias"

    def __init__(self) -> None:
        Metric.__init__(self)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Metric of each variable, of shape (variables,), computed on the tensors' device.
        """
        return (per_image_and_variable(output) - per_image_and_variable(target_data)).mean(dim=-1).mean(dim=0)


class SampleReservoirMetric(Metric):
    """
    Sample reservoir metric.

    Parameters
    ----------
    reservoir_size : int
        The size of the sample reservoir.

    Notes
    -----
    Tracks a sample reservoir to allow computation of statistics on a fixed-size sample of the data.
    """

    name = "sample_reservoir"
    allow_per_batch_evaluation = False

    def __init__(self, reservoir_size: int) -> None:
        self.reservoir_size = reservoir_size
        self.shared_running_state_name = f"_reservoir_{reservoir_size}"
        self.reducer = SampleReservoirReducer(reservoir_size=reservoir_size)
        Metric.__init__(self)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The target and output data, unchanged.
        """
        return target_data, output


class TemporalQuantileBiasMap(SampleReservoirMetric):
    """
    Temporal quantile bias map between the output and the target.

    Parameters
    ----------
    reservoir_size : int
        The size of the sample reservoir.
    quantile : float
        Quantile to compute the temporal bias for.
    """

    name = "temporal_quantile_bias_map"
    allow_per_batch_evaluation = False

    def __init__(self, reservoir_size: int, quantile: float) -> None:
        SampleReservoirMetric.__init__(self, reservoir_size=reservoir_size)
        self.quantile = quantile
        self.reducer = SampleReservoirQuantileBiasMapReducer(reservoir_size=reservoir_size, quantile=quantile)


class TemporalQuantileBias(SampleReservoirMetric):
    """
    Temporal quantile bias between the output and the target.

    Parameters
    ----------
    reservoir_size : int
        The size of the sample reservoir.
    quantile : float
        Quantile to compute the temporal bias for.
    """

    name = "temporal_quantile_bias"
    allow_per_batch_evaluation = False

    def __init__(self, reservoir_size: int, quantile: float) -> None:
        SampleReservoirMetric.__init__(self, reservoir_size=reservoir_size)
        self.quantile = quantile
        self.reducer = SampleReservoirQuantileBiasReducer(reservoir_size=reservoir_size, quantile=quantile)


class SpatioTemporalDistribution(SampleReservoirMetric):
    """
    Spatio-temporal distribution between the output and the target.

    Parameters
    ----------
    reservoir_size : int
        The size of the sample reservoir.
    """

    name = "spatio_temporal_distribution"
    allow_per_batch_evaluation = False

    def __init__(self, reservoir_size: int) -> None:
        SampleReservoirMetric.__init__(self, reservoir_size=reservoir_size)
        self.reducer = SampleReservoirDistributionReducer(reservoir_size=reservoir_size)


class CCC(Metric):
    """
    Lin's concordance correlation coefficient between the target and the output.

    Parameters
    ----------
    eps : float
        Floor of the denominator, to avoid dividing by zero for constant images.

    Notes
    -----
    ``2 * cov / (var_target + var_output + (mean_target - mean_output) ** 2)`` over the pixels of each image of each
    variable, with population variances, averaged over the batch, which leaves one value per variable. It is in [-1, 1]
    and 1 for a perfect match. Unlike the Pearson correlation, it also penalizes a bias and a difference in scale.
    """

    name = "ccc"

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Metric of each variable, of shape (variables,), computed on the tensors' device.
        """
        target = per_image_and_variable(target_data)
        prediction = per_image_and_variable(output)
        mean_target = target.mean(dim=-1)
        mean_prediction = prediction.mean(dim=-1)
        covariance = ((target - mean_target[..., None]) * (prediction - mean_prediction[..., None])).mean(dim=-1)
        denominator = target.var(dim=-1, correction=0) + prediction.var(dim=-1, correction=0)
        denominator = denominator + (mean_target - mean_prediction) ** 2
        return (2 * covariance / denominator.clamp_min(self.eps)).mean(dim=0)


class WassersteinDistance(Metric):
    """
    1D Wasserstein distance between the distributions of the target and output values.

    Notes
    -----
    Computed on the pixel values of each image of each variable, then averaged over the batch, which leaves one value
    per variable.
    It only compares the distributions of the values (e.g. of the temperatures), not their spatial arrangement. With
    the same number of pixels on both sides, it is the mean absolute difference between the sorted values. It has the
    units of the variable, and is 0 for identical distributions.
    """

    name = "wasserstein_distance"

    def __init__(self) -> None:
        Metric.__init__(self)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the metric.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        torch.Tensor
            Metric of each variable, of shape (variables,), computed on the tensors' device.
        """
        sorted_target = per_image_and_variable(target_data).sort(dim=-1).values
        sorted_output = per_image_and_variable(output).sort(dim=-1).values
        return (sorted_output - sorted_target).abs().mean(dim=(0, 2))


class TemporalPowerSpectrum(Metric):
    """
    Temporal power spectrum of the target and of the output over a box of pixels.

    Parameters
    ----------
    box_start : tuple[int, int]
        Pixel indices (i, j) of the first pixel of the box, included.
    box_end : tuple[int, int], optional
        Pixel indices (i, j) of the last pixel of the box, included. Default is up to the image edge.
    stride : int
        Keep every stride-th pixel of the box, in both directions.

    Notes
    -----
    Each call returns the series of the batch; the reducer joins them and computes the spectrum at the end.
    """

    name = "temporal_power_spectrum"
    reducer = PowerSpectrumReducer()

    def __init__(self, box_start: tuple[int, int] = (0, 0), box_end: tuple[int, int] | None = None, stride: int = 8):
        i_stop = None
        j_stop = None
        if box_end is not None:
            i_stop = box_end[0] + 1
            j_stop = box_end[1] + 1
        self.i_slice = slice(box_start[0], i_stop, stride)
        self.j_slice = slice(box_start[1], j_stop, stride)

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Cut the box out of the batch.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data, of shape (batch, variables, rlat, rlon).
        output : torch.Tensor
            The model output data, same shape as ``target_data``.

        Returns
        -------
        torch.Tensor
            Series of shape (variables, batch, pixels, 2), the last axis being target then output.
        """
        box = torch.stack(
            [target_data[:, :, self.i_slice, self.j_slice], output[:, :, self.i_slice, self.j_slice]], dim=-1
        )
        series = box.flatten(start_dim=2, end_dim=3)
        return series.transpose(0, 1)


class SpatialPowerSpectrum(Metric):
    """
    Spatial power spectrum of the target and of the output over a box of pixels, averaged over the days.

    Parameters
    ----------
    box_start : tuple[int, int]
        Pixel indices (i, j) of the first pixel of the box, included.
    box_end : tuple[int, int], optional
        Pixel indices (i, j) of the last pixel of the box, included. Default is up to the image edge.
    grid_spacing_km : float
        Grid spacing in km, see ``radial_power_spectrum``.

    Notes
    -----
    Each day's spectrum is complete, so each call returns the batch-mean spectrum and the sample-weighted mean
    reducer averages it over the days.
    """

    name = "spatial_power_spectrum"

    def __init__(
        self, box_start: tuple[int, int] = (0, 0), box_end: tuple[int, int] | None = None, grid_spacing_km: float = 12.2
    ):
        i_stop = None
        j_stop = None
        if box_end is not None:
            i_stop = box_end[0] + 1
            j_stop = box_end[1] + 1
        self.i_slice = slice(box_start[0], i_stop)
        self.j_slice = slice(box_start[1], j_stop)
        self.grid_spacing_km = grid_spacing_km

    def __call__(self, target_data: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """
        Compute the batch-mean spatial power spectrum of the target and of the output.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth data, of shape (batch, variables, rlat, rlon).
        output : torch.Tensor
            The model output data, same shape as ``target_data``.

        Returns
        -------
        torch.Tensor
            Spectrum of shape (variables, K, 3): wavenumber in cycles/km, target PSD, output PSD.
        """
        box = torch.stack(
            [target_data[:, :, self.i_slice, self.j_slice], output[:, :, self.i_slice, self.j_slice]], dim=-1
        )
        # Curves on the first axis; float32 because torch.fft does not support half precision on every device.
        fields = box.movedim(-1, 0).float()
        wavenumbers, psd = radial_power_spectrum(fields=fields, grid_spacing_km=self.grid_spacing_km)
        batch_mean_psd = psd.mean(dim=1)
        curves = batch_mean_psd.permute(1, 2, 0)
        nb_of_variables = curves.shape[0]
        wavenumber_column = wavenumbers.expand(nb_of_variables, -1)[..., None]
        return torch.cat([wavenumber_column, curves], dim=-1)


# Metrics that can be selected by name in ``training.validation_metrics`` and ``inference.evaluation_metrics``.
AVAILABLE_METRICS: dict[str, type[Metric]] = {
    "min": MinMetric,
    "max": MaxMetric,
    "sum": SumMetric,
    MaxValueAbsoluteError.name: MaxValueAbsoluteError,
    RMSE.name: RMSE,
    CCC.name: CCC,
    WassersteinDistance.name: WassersteinDistance,
    BiasMap.name: BiasMap,
    MeanBias.name: MeanBias,
    DaysAboveThreshold.name: DaysAboveThreshold,
    DaysAboveThresholdMap.name: DaysAboveThresholdMap,
    SpatioTemporalDistribution.name: SpatioTemporalDistribution,
    TemporalQuantileBiasMap.name: TemporalQuantileBiasMap,
    TemporalQuantileBias.name: TemporalQuantileBias,
    TemporalPowerSpectrum.name: TemporalPowerSpectrum,
    SpatialPowerSpectrum.name: SpatialPowerSpectrum,
}


@cache
def _build_metric(config: BaseMetricConfig) -> Metric:
    """
    Build and return an instance of the metric corresponding to the given name.

    Parameters
    ----------
    config : BaseMetricConfig
        Metric configuration object.

    Returns
    -------
    Metric
        Instantiated metric object.
    """
    kwargs = {k: v for k, v in config.model_dump().items() if k not in ["name", "plot", "variables"]}
    return AVAILABLE_METRICS[config.name](**kwargs)


def build_metrics(configs: list[BaseMetricConfig]) -> dict[BaseMetricConfig, Metric]:
    """
    Instantiate metrics from their names.

    Parameters
    ----------
    configs : list[BaseMetricConfig]
        List of metric configuration objects to instantiate.

    Returns
    -------
    dict[BaseMetricConfig, Metric]
        The metric callables with their corresponding configuration objects.

    Raises
    ------
    ValueError
        If a name is not an available metric.
    """
    unknown_metrics = {config.name for config in configs} - set(AVAILABLE_METRICS)
    if unknown_metrics:
        raise ValueError(f"Unknown metrics {sorted(unknown_metrics)}, available: {sorted(AVAILABLE_METRICS)}.")
    return {config.to_key(): _build_metric(config.to_key()) for config in configs}


def reducer_for_metric(config: BaseMetricConfig) -> MetricReducer:
    """
    Get a metric's reducer.

    Parameters
    ----------
    config : BaseMetricConfig
        Metric configuration object.

    Returns
    -------
    MetricReducer
        Reducer configured for the metric, or the batch-mean fallback for diagnostics.
    """
    if config.name in AVAILABLE_METRICS:
        return _build_metric(config.to_key()).reducer
    return BATCH_MEAN_REDUCER


def reducer_for_key(key: str, configs: Mapping[str, BaseMetricConfig]) -> MetricReducer:
    """
    Get the reducer of a logged key.

    Parameters
    ----------
    key : str
        Logged key, e.g. ``rmse``, ``tas/rmse`` or ``tas/mse_loss``.
    configs : Mapping[str, BaseMetricConfig]
        Metric configuration objects keyed by metric as string.

    Returns
    -------
    MetricReducer
        Reducer of the configured metric, the sample-mean reducer for losses (see ``LOSS_METRIC_NAMES``), or the
        batch-mean fallback.
    """
    if key in configs:
        return reducer_for_metric(configs[key])
    if key.rsplit("/", 1)[-1] in LOSS_METRIC_NAMES:
        return SAMPLE_MEAN_REDUCER
    return BATCH_MEAN_REDUCER


def running_consolidation(
    running_metrics: RunningMetrics,
    metrics: dict[str, Any],
    configs: dict[str, BaseMetricConfig],
    batch_size: int,
) -> None:
    """
    Fold the metrics of one batch into the running statistics.

    Parameters
    ----------
    running_metrics : RunningMetrics
        Object managing the running metrics. Updated in place.
    metrics : dict[str, Any]
        Batch metric tensors, possibly on the GPU if they are torch tensors.
    configs : dict[str, BaseMetricConfig]
        Metric configuration objects keyed by metric as string.
    batch_size : int
        Number of samples in the batch.

    Returns
    -------
    None
        The running statistics are updated in place.

    Notes
    -----
    The statistics stay on the device, so there is no GPU synchronization until ``consolidation``.
    """
    for key, batch_metric_object in metrics.items():
        if isinstance(batch_metric_object, str):
            # This key refers to a shared running state, this shared state will be updated by its key
            running_metrics.shared_states[key] = batch_metric_object
            continue
        reducer = reducer_for_key(key, configs)
        running_metrics.running_metrics[key] = reducer.accumulate(
            running_metrics.running_metrics.get(key, None), batch_metric_object, batch_size
        )


def consolidation(
    running_metrics: RunningMetrics,
    configs: dict[str, BaseMetricConfig],
    list_of_variables: list[str] | None = None,
) -> dict[str, float | torch.Tensor | np.ndarray]:
    """
    Consolidate the running statistics into one value per metric, whatever its reduction.

    Parameters
    ----------
    running_metrics : RunningMetrics
        Object managing the running metrics. Contains both running metrics and shared states.
    configs : dict[str, BaseMetricConfig]
        Metric configuration objects keyed by metric as string.
    list_of_variables : list[str], optional
        List of variable names to consider for per-variable metrics that are computed post-consolidation.

    Returns
    -------
    dict[str, float | torch.Tensor | np.ndarray]
        Final value for each metric. Non-scalar tensors (maps) remain tensors.
    """
    results: dict[str, float | torch.Tensor | np.ndarray] = {}
    storage_keys = set(running_metrics.shared_states.values())
    for key, state in chain(running_metrics.running_metrics.items(), running_metrics.shared_states.items()):
        if key in storage_keys:
            continue
        reducer = reducer_for_key(key, configs)
        if key in running_metrics.shared_states:
            state = running_metrics.running_metrics[state]
        value = reducer.finalize(state)
        if isinstance(value, torch.Tensor):
            value = value.cpu()
        # Convert the value to a Python scalar if it is a single-element.
        results[key] = value.item() if (hasattr(value, "shape") and math.prod(value.shape) == 1) else value

    # Update keys that are not yet per variable
    if list_of_variables is None:
        return results
    metric_keys_to_remove = []
    metrics_to_add = {}
    for metric_key, value in results.items():
        if metric_key not in configs:
            continue
        metric_config = configs[metric_key]
        if metric_config.name not in AVAILABLE_METRICS:
            continue
        metric_fn = build_metrics([metric_config])[metric_config.to_key()]
        if not metric_fn.allow_per_batch_evaluation:
            per_variable_metrics_dict = per_variable_metrics(metric_config, value, list_of_variables)
            for var_key, var_value in per_variable_metrics_dict.items():
                if isinstance(var_value, torch.Tensor):
                    per_variable_metrics_dict[var_key] = var_value.cpu()
                if math.prod(per_variable_metrics_dict[var_key].shape) == 1:
                    per_variable_metrics_dict[var_key] = per_variable_metrics_dict[var_key].item()
            metrics_to_add.update(per_variable_metrics_dict)
            metric_keys_to_remove.append(metric_key)
    results.update(metrics_to_add)
    for metric_key in metric_keys_to_remove:
        results.pop(metric_key)

    return results
