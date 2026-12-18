"""Metrics configurations."""

import re
from typing import Any, ClassVar, Literal, Self

from pydantic import SerializeAsAny, model_validator

from resoterre.config.base import BaseConfig, BasePlotConfig


class BaseMetricConfig(BaseConfig):
    """
    Base configuration for metrics.

    Attributes
    ----------
    name : str
        Name of the metric. This is used to resolve the appropriate subclass.
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : BasePlotConfig, optional
        Plot configuration for the metric.
    result_kind : str
        Class attribute, not a configuration field. What a non-scalar result of the metric is: ``"map"`` for an
        (rlat, rlon) map, ``"curves"`` for an (N, 1 + curves) array with the x values in the first column.
    """

    name: str
    variables: tuple[str, ...] | None = None
    plot: BasePlotConfig | None = None

    result_kind: ClassVar[str] = "map"

    _registry: ClassVar[dict[str, type["BaseMetricConfig"]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Register the subclass in the metric registry based on its name attribute.

        Parameters
        ----------
        **kwargs : Any
            Additional keyword arguments passed to the subclass.
        """
        super().__init_subclass__(**kwargs)

        metric_name = cls.__dict__.get("name")
        if not isinstance(metric_name, str):
            raise ValueError(f"Metric subclass {cls.__name__} must define a default string value for 'name'.")
        BaseMetricConfig._registry[metric_name] = cls

    @model_validator(mode="wrap")  # type: ignore[untyped-decorator]
    @classmethod
    def _resolve_subclass(cls, value: Any, handler: Any) -> "BaseMetricConfig":
        """
        Resolve the appropriate subclass of BaseMetricConfig based on the "name" attribute in the input value.

        Parameters
        ----------
        value : Any
            The input value to validate.
        handler : Any
            The default validation handler to call if no subclass resolution is needed.

        Returns
        -------
        BaseMetricConfig
            An instance of the appropriate subclass of BaseMetricConfig.
        """
        # Only dispatch when validating against BaseMetricConfig directly with a dict
        if cls is BaseMetricConfig and isinstance(value, dict):
            metric_name: Any | None = value.get("name")
            target_cls = cls._registry.get(metric_name) if isinstance(metric_name, str) else None
            if target_cls is not None:
                return target_cls.model_validate(value)  # type: ignore[no-any-return]
        # Otherwise, proceed with normal validation for the target subclass
        return handler(value)  # type: ignore[no-any-return]

    def to_key(self) -> Self:
        """
        Return a copy of the metric configuration with the plot attribute set to None.

        Returns
        -------
        Self
            A copy of the metric configuration with the plot attribute set to None.

        Notes
        -----
        The resulting class needs to be hashable to be used as a key in dictionaries or sets.
        """
        return self.model_copy(update={"plot": None})  # type: ignore[no-any-return]

    def unique_string(self, target_variable: str | None = None) -> str:
        """
        Return a unique string representation of the metric configuration.

        Parameters
        ----------
        target_variable : str, optional
            Target variable to include in the unique string. Default is None.

        Returns
        -------
        str
            Unique string representation of the metric configuration.
        """
        if not hasattr(self, "name"):
            raise AttributeError("The metric config must have a 'name' attribute.")
        metric_str = str(self.name)
        for k, v in self.model_dump().items():
            if (k not in ["name", "plot", "variables"]) and v is not None:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if isinstance(v, float):
                        v = f"{v:.6g}"
                    v = str(v).replace("-", "neg").replace("+", "pos").replace(".", "p")
                    v = re.sub(r"[^a-zA-Z0-9_-]", "", v)
                if isinstance(v, tuple):
                    v = "_".join(str(item) for item in v)
                metric_str += f"_{k}_{v}"
        if target_variable is not None:
            metric_str = f"{target_variable}/{metric_str}"
        return metric_str


# Type to use for any field holding metric configs. Pydantic dumps a field by its declared type, so a plain
# BaseMetricConfig field would drop the subclass fields (threshold, quantile, box_start, ...) from model_dump().
MetricConfig = SerializeAsAny[BaseMetricConfig]


class RMSEConfig(BaseMetricConfig):
    """
    Root mean squared error metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["rmse"]
        Name of the root mean squared error metric.
    """

    name: Literal["rmse"] = "rmse"


class CCCConfig(BaseMetricConfig):
    """
    Concordance correlation coefficient metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["ccc"]
        Name of the concordance correlation coefficient metric.
    eps : float
        Small constant to avoid division by zero.
    """

    name: Literal["ccc"] = "ccc"
    eps: float = 1e-8


class WassersteinDistanceConfig(BaseMetricConfig):
    """
    Wasserstein distance metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["wasserstein_distance"]
        Name of the Wasserstein distance metric.
    """

    name: Literal["wasserstein_distance"] = "wasserstein_distance"


class BiasMapConfig(BaseMetricConfig):
    """
    Bias map metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["bias_map"]
        Name of the bias map metric.
    """

    name: Literal["bias_map"] = "bias_map"


class MeanBiasConfig(BaseMetricConfig):
    """
    Mean bias metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["mean_bias"]
        Name of the mean bias metric.
    """

    name: Literal["mean_bias"] = "mean_bias"


class TemporalQuantileBiasMapConfig(BaseMetricConfig):
    """
    Temporal quantile bias map metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["temporal_quantile_bias_map"]
        Name of the temporal quantile bias map metric.
    quantile : float
        Quantile to compute the metric for.
    """

    name: Literal["temporal_quantile_bias_map"] = "temporal_quantile_bias_map"
    quantile: float


class TemporalQuantileBiasConfig(BaseMetricConfig):
    """
    Temporal quantile bias metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["temporal_quantile_bias"]
        Name of the temporal quantile bias metric.
    quantile : float
        Quantile to compute the metric for.
    """

    name: Literal["temporal_quantile_bias"] = "temporal_quantile_bias"
    quantile: float


class TemporalPowerSpectrumConfig(BaseMetricConfig):
    """
    Temporal power spectrum metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["temporal_power_spectrum"]
        Name of the temporal power spectrum metric.
    box_start : tuple[int, int]
        Pixel indices (i, j) of the first pixel of the box, included.
    box_end : tuple[int, int], optional
        Pixel indices (i, j) of the last pixel of the box, included. Default is up to the image edge.
    stride : int
        Keep every stride-th pixel of the box, in both directions.
    """

    name: Literal["temporal_power_spectrum"] = "temporal_power_spectrum"
    box_start: tuple[int, int] = (0, 0)
    box_end: tuple[int, int] | None = None
    stride: int = 8

    result_kind: ClassVar[str] = "curves"


class SpatialPowerSpectrumConfig(BaseMetricConfig):
    """
    Spatial power spectrum metric configuration.

    Attributes
    ----------
    variables : tuple[str, ...], optional
        List of variables to compute the metric for. Default is all variables.
    plot : PlotConfig, optional
        Plot configuration for the metric.
    name : Literal["spatial_power_spectrum"]
        Name of the spatial power spectrum metric.
    box_start : tuple[int, int]
        Pixel indices (i, j) of the first pixel of the box, included.
    box_end : tuple[int, int], optional
        Pixel indices (i, j) of the last pixel of the box, included. Default is up to the image edge.
    grid_spacing_km : float
        Grid spacing in km. Default is 0.11 degrees of the CRCM rotated grid (0.11 x 111.2 km); it is nominal, the
        true rlon spacing shrinks toward the top and bottom of the tile.
    """

    name: Literal["spatial_power_spectrum"] = "spatial_power_spectrum"
    box_start: tuple[int, int] = (0, 0)
    box_end: tuple[int, int] | None = None
    grid_spacing_km: float = 12.2

    result_kind: ClassVar[str] = "curves"
