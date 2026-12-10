from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from scipy import stats

from resoterre.datasets.crcm.crcm_variables import SECONDS_PER_DAY
from resoterre.pipelines.crcm_emulator import metrics
from resoterre.pipelines.crcm_emulator.losses import (
    AVAILABLE_LOSSES,
    LOSS_METRIC_NAMES,
    AsymmetricMAELoss,
    MAELoss,
    MSELoss,
    SSIMLoss,
    fit_gamma_params,
)


def test_mse_loss_per_variable_and_overall():
    output = torch.tensor([[[[1.0, 1.0]], [[3.0, 5.0]]]])
    target = torch.zeros_like(output)
    loss = MSELoss()
    assert loss.per_variable(output, target).tolist() == pytest.approx([1.0, 17.0])
    assert loss(output, target).item() == pytest.approx(9.0)


def test_mae_loss_per_variable_and_overall():
    output = torch.tensor([[[[1.0, -1.0]], [[3.0, -5.0]]]])
    target = torch.zeros_like(output)
    loss = MAELoss()
    assert loss.per_variable(output, target).tolist() == pytest.approx([1.0, 4.0])
    assert loss(output, target).item() == pytest.approx(2.5)
    assert set(AVAILABLE_LOSSES) == {"mse", "mae", "asymmetric_mae", "ssim"}


def test_asymmetric_mae_matches_doury_formula_and_mae_on_dry_or_overestimated_days():
    alpha = torch.tensor([[0.6, 1.5], [2.0, 0.9]], dtype=torch.float32)
    scale = torch.tensor([[8.0, 4.0], [5.0, 12.0]], dtype=torch.float32)
    loss = AsymmetricMAELoss(alpha=alpha, scale=scale, wet_day_threshold=1.0)
    mae = MAELoss()

    # Dry days (target <= 1.0) and overestimation (output >= target) reduce exactly to plain MAE
    dry_target = torch.tensor([[[[0.0, 0.5], [1.0, 0.2]]]])
    dry_output = torch.tensor([[[[0.0, 0.0], [0.0, 2.0]]]])
    assert loss(dry_output, dry_target).item() == pytest.approx(mae(dry_output, dry_target).item())

    wet_target = torch.tensor([[[[0.5, 5.0], [20.0, 50.0]]]])
    over_output = wet_target + 3.0
    assert loss(over_output, wet_target).item() == pytest.approx(mae(over_output, wet_target).item())

    # Rainy-day underestimation matches |y - y_hat| + G(y - 1)^2 * max(0, y - y_hat)
    output = torch.tensor([[[[0.2, 2.0], [25.0, 10.0]]]], requires_grad=True)
    excess = np.maximum(wet_target.numpy() - 1.0, 0.0)
    gamma_cdf = stats.gamma.cdf(excess, a=alpha.numpy(), scale=scale.numpy())
    expected = (
        np.abs(wet_target.numpy() - output.detach().numpy())
        + (gamma_cdf**2) * np.maximum(wet_target.numpy() - output.detach().numpy(), 0.0)
    ).mean()

    value = loss(output, wet_target)
    assert value.item() == pytest.approx(expected, rel=1e-5)
    assert loss.per_variable(output, wet_target).tolist() == pytest.approx([expected], rel=1e-5)
    assert value.item() > mae(output, wet_target).item()

    # Gradients flow cleanly and penalize underestimation more strongly than overestimation
    value.backward()
    assert output.grad is not None
    assert torch.isfinite(output.grad).all()
    assert abs(output.grad[0, 0, 1, 1].item()) > abs(output.grad[0, 0, 1, 0].item())


def test_asymmetric_mae_handles_nan_params_and_netcdf_io(tmp_path: Path) -> None:
    alpha = np.array([[1.0, np.nan], [2.0, 0.8]], dtype=np.float32)
    scale = np.array([[5.0, np.nan], [4.0, 10.0]], dtype=np.float32)
    nc_path = tmp_path / "gamma_params.nc"
    xr.Dataset({"alpha": (("rlat", "rlon"), alpha), "scale": (("rlat", "rlon"), scale)}).to_netcdf(
        nc_path, engine="h5netcdf"
    )

    loss = AsymmetricMAELoss.from_netcdf(nc_path)
    target = torch.full((1, 1, 2, 2), 10.0)
    output = torch.full((1, 1, 2, 2), 2.0, requires_grad=True)
    value = loss(output, target)
    assert torch.isfinite(value)
    value.backward()
    assert output.grad is not None and torch.isfinite(output.grad).all()
    # Pixel (0, 1) has NaN gamma params so its gradient equals plain MAE (-1 / 4)
    assert output.grad[0, 0, 0, 1].item() == pytest.approx(-0.25)

    bad_nc = tmp_path / "missing.nc"
    xr.Dataset({"alpha": (("rlat", "rlon"), alpha)}).to_netcdf(bad_nc, engine="h5netcdf")
    with pytest.raises(ValueError, match="missing variables"):
        AsymmetricMAELoss.from_netcdf(bad_nc)

    with pytest.raises(ValueError, match="same shape"):
        AsymmetricMAELoss(alpha=torch.ones(2, 2), scale=torch.ones(2, 3))
    with pytest.raises(ValueError, match="scalar or 2D"):
        AsymmetricMAELoss(alpha=torch.ones(2), scale=torch.ones(2))
    with pytest.raises(ValueError, match="positive"):
        AsymmetricMAELoss(alpha=-1.0, scale=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        AsymmetricMAELoss(alpha=1.0, scale=1.0, wet_day_threshold=-0.5)


def test_fit_gamma_params_and_from_dataset(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    wet_series = rng.gamma(shape=1.5, scale=6.0, size=200)
    excess = np.zeros((200, 1, 2), dtype=np.float64)
    excess[:, 0, 0] = wet_series
    excess[0, 0, 1] = 2.0  # only 1 wet day -> below min_wet_days=2

    alpha, scale = fit_gamma_params(excess)
    expected_alpha, _, expected_scale = stats.gamma.fit(wet_series, floc=0)
    assert alpha[0, 0] == pytest.approx(expected_alpha, rel=1e-6)
    assert scale[0, 0] == pytest.approx(expected_scale, rel=1e-6)
    assert np.isnan(alpha[0, 1]) and np.isnan(scale[0, 1])

    # Fit across two years of cftime-indexed synthetic CRCM pr (kg m-2 s-1), save and reload
    times = xr.date_range("2000-01-01", "2001-12-31", freq="D", calendar="standard", use_cftime=True).values
    pr_mm_day = np.where(rng.random((len(times), 2, 2)) < 0.5, 0.2, 1.0 + rng.gamma(1.2, 8.0, (len(times), 2, 2)))
    crcm_ds = xr.Dataset(
        {"pr": (("time", "rlat", "rlon"), pr_mm_day / SECONDS_PER_DAY)},
        coords={"time": times, "rlat": [0.0, 1.0], "rlon": [0.0, 1.0]},
    )

    class _FakeDataset:
        valid_time_idx = {"sim_a": [(i, i) for i in range(len(times))]}

        def get_open_dataset(self, dataset_type: str, key: str) -> xr.Dataset:
            return crcm_ds

    save_path = tmp_path / "pr_gamma_params.nc"
    loss = AsymmetricMAELoss.from_dataset(_FakeDataset(), wet_day_threshold=1.0, save_path=save_path)
    assert save_path.is_file()

    y0_a, y0_s = fit_gamma_params(pr_mm_day[:366] - 1.0)
    y1_a, y1_s = fit_gamma_params(pr_mm_day[366:] - 1.0)
    np.testing.assert_allclose(loss.alpha.numpy(), ((y0_a + y1_a) / 2).astype(np.float32), rtol=1e-5)
    np.testing.assert_allclose(loss.scale.numpy(), ((y0_s + y1_s) / 2).astype(np.float32), rtol=1e-5)

    reloaded = AsymmetricMAELoss.from_netcdf(save_path)
    assert torch.equal(loss.alpha, reloaded.alpha)
    assert torch.equal(loss.scale, reloaded.scale)


def test_ssim_loss_is_zero_for_identical_data_and_per_variable_has_one_value_per_channel():
    data = torch.rand(2, 2, 192, 192) * 2 - 1
    loss = SSIMLoss()
    assert loss(data, data).item() == pytest.approx(0.0, abs=1e-4)
    per_variable = loss.per_variable(data, torch.rand(2, 2, 192, 192) * 2 - 1)
    assert per_variable.shape == (2,)


def test_loss_metric_names_follow_available_losses_and_use_the_sample_mean_reducer():
    assert set(LOSS_METRIC_NAMES) == {"loss"} | {f"{name}_loss" for name in AVAILABLE_LOSSES}
    for name in LOSS_METRIC_NAMES:
        assert isinstance(metrics.reducer_for_key(name, {}), metrics.SampleMeanReducer)
        assert isinstance(metrics.reducer_for_key(f"tas/{name}", {}), metrics.SampleMeanReducer)
