"""
Losses of the CRCM emulator.

Notes
-----
Adding new losses:

1. Define a class inheriting from ``Loss`` with a ``forward`` returning the scalar loss over all variables, and a
    ``per_variable`` method returning the loss of each variable (shape ``(variables,)``), which is what the
    trainer uses.
2. Add the class to ``AVAILABLE_LOSSES`` under its name.
3. Its weight is then set by name in ``loss.default`` or ``loss.variables`` of the configuration.

Logging and reduction:

The total loss and each term are logged with the metrics under the names in ``LOSS_METRIC_NAMES`` (``loss`` and
``<name>_loss``, e.g. ``mse_loss``), plus ``<variable>/<name>_loss`` per variable. These names follow
``AVAILABLE_LOSSES``, so a new loss is logged without further registration.

Across batches, every logged loss is averaged with the sample-mean reducer (``SAMPLE_MEAN_REDUCER`` in
``resoterre.pipelines.crcm_emulator.metrics``), which weights each batch by its number of samples so that a partial
last batch counts less. ``reducer_for_key`` in that module selects it for any key whose last part (after
``<variable>/``) is in ``LOSS_METRIC_NAMES``. There is currently no per-loss choice of reducer: to change it for all
losses, edit ``reducer_for_key``.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import xarray as xr
from scipy import special
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure

from resoterre.datasets.crcm.crcm_variables import to_target_units


logger = logging.getLogger(__name__)


def fit_gamma_params(excess: np.ndarray, min_wet_days: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit Gamma distribution shape and scale parameters per grid point by maximum likelihood.

    Computes the same zero-location MLE as ``scipy.stats.gamma.fit(..., floc=0)``, vectorized over
    the spatial dimensions using Minka's generalized Newton update.

    Parameters
    ----------
    excess : numpy.ndarray
        Excess precipitation above the wet-day threshold, of shape ``(time, height, width)``.
        Non-positive or non-finite values are treated as dry days and excluded.
    min_wet_days : int
        Minimum number of wet days required at a grid point to fit parameters. Defaults to 2.

    Returns
    -------
    alpha : numpy.ndarray
        Fitted Gamma shape parameter per grid point, of shape ``(height, width)`` (NaN where unfitted).
    scale : numpy.ndarray
        Fitted Gamma scale parameter per grid point, of shape ``(height, width)`` (NaN where unfitted).
    """
    wet = np.isfinite(excess) & (excess > 0)
    count = wet.sum(axis=0)
    enough = count >= min_wet_days
    shape = count.shape

    sum_x = np.where(wet, excess, 0.0).sum(axis=0, dtype=np.float64)
    mean_x = np.divide(sum_x, count, out=np.full(shape, np.nan, dtype=np.float64), where=enough)
    log_sum = np.where(wet, np.log(np.where(wet, excess, 1.0)), 0.0).sum(axis=0, dtype=np.float64)
    mean_log_x = np.divide(log_sum, count, out=np.full(shape, np.nan, dtype=np.float64), where=enough)
    s = np.log(mean_x) - mean_log_x

    valid = np.isfinite(s) & (s > 0)
    alpha = np.full(shape, np.nan, dtype=np.float64)
    if valid.any():
        sv = s[valid]
        av = (3.0 - sv + np.sqrt((sv - 3.0) ** 2 + 24.0 * sv)) / (12.0 * sv)
        for _ in range(10):
            inv_av = 1.0 / av + (np.log(av) - special.digamma(av) - sv) / (
                av * av * (1.0 / av - special.polygamma(1, av))
            )
            av = 1.0 / inv_av
        alpha[valid] = av
    scale = mean_x / alpha
    return alpha, scale


class Loss(nn.Module):  # type: ignore[misc]
    """Base class of the losses of the CRCM emulator."""

    def per_variable(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the loss of each variable.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Loss of each variable, of shape (variables,).
        """
        raise NotImplementedError


class MSELoss(Loss):
    """Mean squared error."""

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the mean squared error over all variables.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        return nn.functional.mse_loss(output, target)

    def per_variable(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the mean squared error of each variable.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Loss of each variable, of shape (variables,).
        """
        return ((output - target) ** 2).mean(dim=(0, 2, 3))


class MAELoss(Loss):
    """Mean absolute error."""

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the mean absolute error over all variables.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        return nn.functional.l1_loss(output, target)

    def per_variable(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the mean absolute error of each variable.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Loss of each variable, of shape (variables,).
        """
        return (output - target).abs().mean(dim=(0, 2, 3))


class AsymmetricMAELoss(MAELoss):
    """
    Asymmetric mean absolute error for precipitation from Doury et al. (2024).

    Extends ``MAELoss`` with a Gamma-CDF-weighted underestimation penalty on rainy days:
    ``|y - y_hat| + G(y - tau; alpha, scale)^2 * max(0, y - y_hat)``, where ``G`` is the CDF of a Gamma
    distribution with shape ``alpha`` and scale ``scale`` evaluated on excess precipitation above
    ``wet_day_threshold`` ``tau`` (in mm/day).

    Parameters
    ----------
    alpha : torch.Tensor | float
        Gamma shape parameter, either a scalar or a 2D spatial map of shape ``(height, width)``.
    scale : torch.Tensor | float
        Gamma scale parameter, same shape as ``alpha``.
    wet_day_threshold : float
        Precipitation threshold in mm/day separating dry and rainy days. Defaults to 1.0.

    Raises
    ------
    ValueError
        If ``alpha`` and ``scale`` have different shapes, are not 0D or 2D, contain non-positive finite
        values, or if ``wet_day_threshold`` is negative.
    """

    alpha: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        alpha: torch.Tensor | float,
        scale: torch.Tensor | float,
        wet_day_threshold: float = 1.0,
    ) -> None:
        super().__init__()
        alpha_tensor = torch.as_tensor(alpha, dtype=torch.float32)
        scale_tensor = torch.as_tensor(scale, dtype=torch.float32)
        if alpha_tensor.shape != scale_tensor.shape:
            raise ValueError(
                f"alpha and scale must have the same shape, got {tuple(alpha_tensor.shape)} and "
                f"{tuple(scale_tensor.shape)}."
            )
        if alpha_tensor.ndim not in (0, 2):
            raise ValueError(f"alpha and scale must be scalar or 2D (height, width), got {alpha_tensor.ndim}D.")
        if bool((alpha_tensor[torch.isfinite(alpha_tensor)] <= 0).any()) or bool(
            (scale_tensor[torch.isfinite(scale_tensor)] <= 0).any()
        ):
            raise ValueError("Gamma shape (alpha) and scale parameters must be positive.")
        if wet_day_threshold < 0.0:
            raise ValueError(f"wet_day_threshold must be non-negative, got {wet_day_threshold}.")
        self.register_buffer("alpha", alpha_tensor)
        self.register_buffer("scale", scale_tensor)
        self.wet_day_threshold = wet_day_threshold

    @classmethod
    def from_netcdf(cls, path: Path | str, wet_day_threshold: float = 1.0) -> "AsymmetricMAELoss":
        """
        Load Gamma ``alpha`` and ``scale`` maps from a NetCDF file.

        Parameters
        ----------
        path : Path | str
            Path to a NetCDF dataset containing ``alpha`` and ``scale`` variables.
        wet_day_threshold : float
            Precipitation threshold in mm/day separating dry and rainy days. Defaults to 1.0.

        Returns
        -------
        AsymmetricMAELoss
            Loss instance initialized with the loaded parameter maps.

        Raises
        ------
        ValueError
            If ``alpha`` or ``scale`` is missing from the dataset.
        """
        with xr.open_dataset(path) as ds:
            missing = {"alpha", "scale"} - set(ds.data_vars)
            if missing:
                raise ValueError(f"Gamma parameter file {path} is missing variables: {sorted(missing)}.")
            alpha = torch.as_tensor(ds["alpha"].to_numpy(), dtype=torch.float32)
            scale = torch.as_tensor(ds["scale"].to_numpy(), dtype=torch.float32)
        return cls(alpha=alpha, scale=scale, wet_day_threshold=wet_day_threshold)

    @classmethod
    def from_dataset(
        cls,
        dataset: Any,
        wet_day_threshold: float = 1.0,
        save_path: Path | str | None = None,
    ) -> "AsymmetricMAELoss":
        """
        Fit yearly per-pixel Gamma parameters on a training dataset and build ``AsymmetricMAELoss``.

        Follows Doury et al. (2024): converts CRCM ``pr`` to mm/day, fits a Gamma distribution per grid point
        for each simulation and year on rainy-day excess above ``wet_day_threshold``, and averages ``alpha``
        and ``scale`` across years. Optionally saves the maps to NetCDF for reuse.

        Parameters
        ----------
        dataset : Any
            CRCM emulator dataset exposing ``valid_time_idx`` and ``get_open_dataset("crcm", sim)``.
        wet_day_threshold : float
            Precipitation threshold in mm/day separating dry and rainy days. Defaults to 1.0.
        save_path : Path | str, optional
            If provided, writes the fitted ``alpha`` and ``scale`` maps to this NetCDF path.

        Returns
        -------
        AsymmetricMAELoss
            Loss instance initialized with the fitted parameter maps.

        Raises
        ------
        ValueError
            If no simulation in ``dataset`` has valid ``pr`` samples.
        """
        alpha_sum: np.ndarray | None = None
        scale_sum: np.ndarray | None = None
        valid_years: np.ndarray | None = None
        spatial_dims: tuple[str, ...] | None = None
        spatial_coords: dict[str, xr.DataArray] = {}

        for sim, pairs in dataset.valid_time_idx.items():
            if not pairs:
                continue
            ds = dataset.get_open_dataset("crcm", sim)
            if "pr" not in ds.data_vars:
                continue
            crcm_idxs = sorted({crcm_idx for _, crcm_idx in pairs})
            is_contiguous = crcm_idxs[-1] - crcm_idxs[0] + 1 == len(crcm_idxs)
            pr_da = (
                ds["pr"].isel(time=slice(crcm_idxs[0], crcm_idxs[-1] + 1))
                if is_contiguous
                else ds["pr"].isel(time=crcm_idxs)
            )
            if alpha_sum is None or scale_sum is None or valid_years is None or spatial_dims is None:
                spatial_dims = tuple(str(dim) for dim in pr_da.dims[1:])
                spatial_coords = {dim: pr_da.coords[dim] for dim in spatial_dims if dim in pr_da.coords}
                spatial_shape = tuple(pr_da.sizes[dim] for dim in spatial_dims)
                alpha_sum = np.zeros(spatial_shape, dtype=np.float64)
                scale_sum = np.zeros(spatial_shape, dtype=np.float64)
                valid_years = np.zeros(spatial_shape, dtype=np.int64)

            years_coord = pr_da["time"].dt.year.values
            for year in np.unique(years_coord):
                year_values = np.asarray(pr_da.isel(time=years_coord == year).values, dtype=np.float64)
                excess = to_target_units(year_values, "mm_per_day") - wet_day_threshold
                year_alpha, year_scale = fit_gamma_params(excess)
                valid = np.isfinite(year_alpha) & np.isfinite(year_scale)
                alpha_sum[valid] += year_alpha[valid]
                scale_sum[valid] += year_scale[valid]
                valid_years[valid] += 1

        if alpha_sum is None or scale_sum is None or valid_years is None or spatial_dims is None:
            raise ValueError(
                "Cannot fit Gamma parameters for asymmetric_mae: no valid 'pr' training samples found. "
                "Provide loss.gamma_params_path or training data."
            )

        has_fit = valid_years > 0
        mean_alpha = np.divide(alpha_sum, valid_years, out=np.full(alpha_sum.shape, np.nan), where=has_fit).astype(
            np.float32
        )
        mean_scale = np.divide(scale_sum, valid_years, out=np.full(scale_sum.shape, np.nan), where=has_fit).astype(
            np.float32
        )
        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            xr.Dataset(
                data_vars={
                    "alpha": (spatial_dims, mean_alpha, {"long_name": "Gamma distribution shape parameter"}),
                    "scale": (
                        spatial_dims,
                        mean_scale,
                        {"long_name": "Gamma distribution scale parameter", "units": "mm/day"},
                    ),
                },
                coords=spatial_coords,
                attrs={"wet_day_threshold_mm_per_day": wet_day_threshold},
            ).to_netcdf(out_path, engine="h5netcdf")
            logger.info("Saved precipitation Gamma parameters to %s", out_path)
        return cls(
            alpha=torch.as_tensor(mean_alpha, dtype=torch.float32),
            scale=torch.as_tensor(mean_scale, dtype=torch.float32),
            wet_day_threshold=wet_day_threshold,
        )

    def _underestimation_penalty(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the pixel-wise Gamma-weighted underestimation penalty.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Pixel-wise underestimation penalty with the same shape as ``output``.
        """
        with torch.no_grad():
            excess = torch.relu(target - self.wet_day_threshold)
            alpha = self.alpha.to(dtype=target.dtype)
            scale = self.scale.to(dtype=target.dtype)
            gamma_cdf = torch.special.gammainc(alpha, excess / scale)
            weight = torch.nan_to_num(gamma_cdf, nan=0.0).square()
        return weight * torch.relu(target - output)

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the asymmetric mean absolute error over all variables.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        return super().forward(output, target) + self._underestimation_penalty(output, target).mean()

    def per_variable(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the asymmetric mean absolute error of each variable.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Loss of each variable, of shape (variables,).
        """
        return super().per_variable(output, target) + self._underestimation_penalty(output, target).mean(dim=(0, 2, 3))


class SSIMLoss(Loss):
    """
    One minus the multi-scale structural similarity index, for targets in [-1, 1].

    Parameters
    ----------
    data_range : tuple[float, float]
        Range of the target values.
    """

    def __init__(self, data_range: tuple[float, float] = (-1.0, 1.0)) -> None:
        super().__init__()
        self.ssim = MultiScaleStructuralSimilarityIndexMeasure(data_range=data_range)

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the loss over all variables at once.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Scalar loss.
        """
        loss: torch.Tensor = 1 - self.ssim(output, target)
        return loss

    def per_variable(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the loss of each variable.

        Parameters
        ----------
        output : torch.Tensor
            Model output, of shape (batch, variables, height, width).
        target : torch.Tensor
            Ground truth, same shape as ``output``.

        Returns
        -------
        torch.Tensor
            Loss of each variable, of shape (variables,).
        """
        return torch.stack([self(output[:, i : i + 1], target[:, i : i + 1]) for i in range(output.shape[1])])


# Losses that can be combined in ``training_loss_computation``, by name.
AVAILABLE_LOSSES: dict[str, type[Loss]] = {
    "mse": MSELoss,
    "mae": MAELoss,
    "asymmetric_mae": AsymmetricMAELoss,
    "ssim": SSIMLoss,
}

# Names under which the total loss and each loss term are logged with the metrics (e.g. ``mse_loss``).
LOSS_METRIC_NAMES: tuple[str, ...] = ("loss", *(f"{name}_loss" for name in AVAILABLE_LOSSES))
