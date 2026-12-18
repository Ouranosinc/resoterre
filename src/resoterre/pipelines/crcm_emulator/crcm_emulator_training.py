"""Module for training the CRCM emulator."""

import logging
import math
import random
from collections.abc import Sized
from datetime import datetime
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils import data as td
from tqdm import tqdm

from resoterre.config import BaseMetricConfig, CRCMEmulatorConfig
from resoterre.config.metrics import SpatialPowerSpectrumConfig, TemporalPowerSpectrumConfig
from resoterre.data_management.timeseries import MultiTimeseries
from resoterre.datasets.cmip6.cmip6_variables import cmip6_variables
from resoterre.datasets.crcm.crcm_variables import crcm_variables, is_unit_only_normalization
from resoterre.hybrid_data_loaders.crcm_emulator_data_loader import CRCMEmulatorDataset
from resoterre.logging_utils import CustomLogging
from resoterre.ml.network_manager import NeuralNetworksManager
from resoterre.ml.neural_networks_basic import CyclicalDateEncoding
from resoterre.ml.neural_networks_unet import UNet
from resoterre.ml.training_utils import NNTraining, with_split
from resoterre.pipelines.crcm_emulator.crcm_emulator_baselines import InterpolationBaseline, single_valued_results
from resoterre.pipelines.crcm_emulator.crcm_emulator_workflow import (
    crcm_emulator_metrics_mapping,
    crcm_emulator_parse_config,
)
from resoterre.pipelines.crcm_emulator.crcm_emulator_zarr import PredictionZarrWriter
from resoterre.pipelines.crcm_emulator.diagnostics_output import diagnostic_plot_data, diagnostic_plot_kwargs
from resoterre.pipelines.crcm_emulator.experiment_logger import config_to_experiment_parameters
from resoterre.pipelines.crcm_emulator.losses import AVAILABLE_LOSSES, AsymmetricMAELoss, Loss
from resoterre.pipelines.crcm_emulator.metrics import (
    RunningMetrics,
    build_metrics,
    consolidation,
    denormalize_crcm,
    mean_power_spectrum,
    metrics_to_floats,
    process_batch_metric,
    radial_power_spectrum,
    running_consolidation,
)
from resoterre.plots.ml_sample_plot import balanced_ml_sample_figure


logger = logging.getLogger(__name__)
progress_logger = CustomLogging(caller=logger)


def read_gcm_cells(
    dataset: CRCMEmulatorDataset, variable: str, cells_i: np.ndarray, cells_j: np.ndarray
) -> torch.Tensor | None:
    """
    Read the raw GCM series of a period at the given cells.

    Parameters
    ----------
    dataset : CRCMEmulatorDataset
        Dataset of the period; its raw GCM zarr is read on the days of ``valid_time_idx``.
    variable : str
        Name of the GCM variable.
    cells_i : np.ndarray
        Indices of the GCM cells along rlat.
    cells_j : np.ndarray
        Indices of the GCM cells along rlon.

    Returns
    -------
    torch.Tensor | None
        Series of shape (days, len(cells_i), len(cells_j)), or None if the variable is missing from a GCM zarr of the
        period.

    Notes
    -----
    The simulations of the period are joined end to end, in the order the unshuffled loader yields them.
    """
    series_parts = []
    for gcm_str, time_pairs in dataset.valid_time_idx.items():
        # Every simulation has an entry, empty when it has no day in this period.
        if not time_pairs:
            continue
        gcm_dataset = dataset.get_open_dataset("gcm", gcm_str)
        if variable not in gcm_dataset:
            return None
        gcm_indices = [gcm_idx for gcm_idx, _ in time_pairs]
        gcm_variable = gcm_dataset[variable]
        time_dim, i_dim, j_dim = gcm_variable.dims
        part = gcm_variable.isel({time_dim: gcm_indices, i_dim: cells_i, j_dim: cells_j}).values
        series_parts.append(part)
    series = torch.from_numpy(np.concatenate(series_parts, axis=0))
    return series


class CRCMEmulatorTrainingFromConfig(NNTraining):
    """
    Class for training the CRCM emulator from a configuration.

    Parameters
    ----------
    config : CRCMEmulatorConfig
        Configuration for the CRCM emulator training.
    """

    def __init__(self, config: CRCMEmulatorConfig) -> None:
        self.config = crcm_emulator_parse_config(config)
        # ToDo: choose between self.config.paths.output and self.config.paths.models
        if self.config.experiment_name is None:
            raise ValueError("Experiment name must be specified in the configuration.")
        seed = self.config.training.seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        super().__init__(
            experiment_name=self.config.experiment_name,
            path_models=self.config.paths.output,
            training_metrics_monitor=["loss"],
            validation_metrics_monitor=["validation_loss"],
            logger_config=self.config.logger,
        )
        self.train_generator: torch.Generator | None = None
        self.dataset = self.build_dataset(list(self.config.data.training_periods.values()))
        if len(self.dataset) > 0:
            self.train_data_loader = self.build_data_loader(self.dataset, shuffle=True)
            logger.info(
                "Initialized training DataLoader with %d samples, batch size %d",
                len(self.dataset),
                self.config.data.batch_size,
            )
        # one dataset and data loader per key of data.validation_periods, metrics are reported by key
        self.validation_datasets: dict[str, CRCMEmulatorDataset] = {}
        self.validation_data_loaders: dict[str, td.DataLoader[Any]] = {}
        for key, period in self.config.data.validation_periods.items():
            validation_dataset = self.build_dataset([period])
            if len(validation_dataset) == 0:
                logger.warning("No validation samples match validation_periods['%s'], it is skipped.", key)
                continue
            self.validation_datasets[key] = validation_dataset
            self.validation_data_loaders[key] = self.build_data_loader(validation_dataset, shuffle=False)
            logger.info(
                "Initialized validation DataLoader '%s' with %d samples, batch size %d",
                key,
                len(validation_dataset),
                self.config.data.batch_size,
            )
        if self.validation_data_loaders:
            # the base class only runs the validation loop when a validation data loader is set
            self.validation_data_loader = next(iter(self.validation_data_loaders.values()))
        if self.config.data.coarsen_factor is None:
            raise ValueError("Coarsen factor must be specified in the configuration.")
        self.check_loss_weights()
        self.check_target_normalization()
        self.date_encoding = CyclicalDateEncoding().to(self.config.training.device)
        self.validation_figure_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        # per metric: (weighted sum, total weight), kept as tensors on the device until consolidation()
        self.running_validation_metrics: RunningMetrics = RunningMetrics()
        # Interpolation baseline metrics, computed once, re-logged at each validation (see score_interpolation_baseline)
        self.interpolation_baseline_metrics: dict[str, float] = {}
        # GCM power of each temporal power spectrum, by "<metric>_<period key>"; the GCM never changes during a run
        self.gcm_power_spectra: dict[str, torch.Tensor] = {}
        self.init_unet()
        self.loss_functions = self.build_loss_functions()

    def build_dataset(self, time_periods: list[list[datetime]]) -> CRCMEmulatorDataset:
        """
        Build a dataset over the given time periods, from the configured preprocessed GCM and CRCM data.

        Parameters
        ----------
        time_periods : list[list[datetime]]
            Time periods of the dataset, e.g. ``config.data.training_periods``.

        Returns
        -------
        CRCMEmulatorDataset
            The dataset.
        """
        if self.config.preprocessing.gcm.path is None:
            raise ValueError("Path to GCM preprocessing must be specified in the configuration.")
        if self.config.preprocessing.crcm.path is None:
            raise ValueError("Path to CRCM preprocessing must be specified in the configuration.")
        return CRCMEmulatorDataset(
            path_gcm_preprocessing=self.config.preprocessing.gcm.path,
            path_crcm_preprocessing=self.config.preprocessing.crcm.path,
            simulations=self.config.preprocessing.simulations,
            gcm_variables=self.config.data.gcm_variables,
            crcm_variables=self.config.data.crcm_variables,
            time_periods=time_periods,
            max_open_datasets=self.config.data.max_open_datasets,
            emission_names=self.config.data.emission_names,
            target_normalization=self.config.data.target_normalization,
        )

    def build_data_loader(self, dataset: CRCMEmulatorDataset, shuffle: bool) -> td.DataLoader[Any]:
        """
        Build a data loader with the configured batch size and number of workers.

        Parameters
        ----------
        dataset : CRCMEmulatorDataset
            The dataset to load.
        shuffle : bool
            Whether to shuffle the samples.

        Returns
        -------
        td.DataLoader
            The data loader.
        """
        num_workers = self.config.data.num_workers
        generator = None
        if shuffle and self.config.training.seed is not None:
            # dedicated generator for the shuffling order and the worker seeds, reseeded every epoch (see train_loop)
            self.train_generator = torch.Generator().manual_seed(self.config.training.seed)
            generator = self.train_generator
        return td.DataLoader(
            dataset,
            batch_size=self.config.data.batch_size,
            shuffle=shuffle,
            generator=generator,
            num_workers=num_workers,
            prefetch_factor=self.config.data.prefetch_factor if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
            multiprocessing_context="spawn",
            pin_memory=True,
        )

    def build_test_data_loaders(self) -> dict[str, td.DataLoader[Any]]:
        """
        Build one test data loader per key of ``data.test_periods``.

        Returns
        -------
        dict[str, td.DataLoader]
            The test data loaders by key (the dataset is ``loader.dataset``). Keys without samples are skipped.

        Raises
        ------
        ValueError
            If no test period is configured, or if no sample matches any of the test periods.
        """
        if not self.config.data.test_periods:
            raise ValueError("Set data.test_periods in the configuration.")
        data_loaders = {}
        for key, period in self.config.data.test_periods.items():
            test_dataset = self.build_dataset([period])
            if len(test_dataset) == 0:
                logger.warning("No test samples match test_periods['%s'], it is skipped.", key)
                continue
            data_loaders[key] = self.build_data_loader(test_dataset, shuffle=False)
        if not data_loaders:
            raise ValueError("No test samples match test_periods and the selected variables.")
        return data_loaders

    def init_unet(self) -> None:
        """
        Initialize the UNet model.

        Notes
        -----
        This function is responsible for initializing the UNet model and its optimizer.
        """
        if self.config.model.kernel_size is None:
            raise ValueError("Kernel size must be specified in the configuration.")
        if self.config.model.initial_num_of_hidden_channels is None:
            raise ValueError("Initial number of hidden channels must be specified in the configuration.")
        if self.config.model.depth is None:
            raise ValueError("Depth must be specified in the configuration.")
        if self.config.data.coarsen_factor is None:
            raise ValueError("Coarsen factor must be specified in the configuration.")
        self.models["UNet"] = UNet(
            in_channels=self.dataset.num_input_channels,
            out_channels=self.dataset.num_output_channels,
            kernel_size=self.config.model.kernel_size,
            initial_nb_of_hidden_channels=self.config.model.initial_num_of_hidden_channels,
            depth=self.config.model.depth,
            resolution_increase_layers=int(math.log2(self.config.data.coarsen_factor)),
            go_to_1x1=True,
            h_in=self.config.data.tile_size // self.config.data.coarsen_factor,
            w_in=self.config.data.tile_size // self.config.data.coarsen_factor,
            linear_size=self.dataset.num_linear_inputs,
            reduction_ratio=self.config.model.reduction_ratio,
            linear_embedding_sizes=self.config.model.linear_embedding_sizes,
        )
        self.optimizers["UNet"] = NeuralNetworksManager.optimizer_setup(
            self.models["UNet"].parameters(), self.config.optimizer
        )
        training_config = self.config.training
        if training_config.lr_scheduler and self.train_data_loader is not None:
            total_steps = training_config.nb_of_epochs * len(self.train_data_loader)
            self.setup_lr_schedulers(
                total_steps=total_steps,
                warmup_steps=training_config.lr_warmup_steps,
                eta_min=training_config.lr_min,
            )
        self.patience = training_config.early_stopping_patience

    def build_loss_functions(self) -> dict[str, torch.nn.Module]:
        """
        Instantiate the loss functions with a positive weight in the configuration.

        Returns
        -------
        dict[str, torch.nn.Module]
            Active loss modules keyed by loss name.
        """
        active = {
            name for weights in self.resolved_loss_weights().values() for name, weight in weights.items() if weight > 0
        }
        loss_functions: dict[str, torch.nn.Module] = {}
        for name in active:
            if name == "asymmetric_mae":
                gamma_path = self.config.loss.gamma_params_path
                if gamma_path is None and self.config.paths.output is not None:
                    gamma_path = self.config.paths.output / "pr_gamma_params.nc"
                if gamma_path is not None and gamma_path.is_file():
                    logger.info("Loading precipitation Gamma parameters from %s", gamma_path)
                    loss_functions[name] = AsymmetricMAELoss.from_netcdf(gamma_path)
                else:
                    logger.info("Fitting precipitation Gamma parameters from the training dataset")
                    loss_functions[name] = AsymmetricMAELoss.from_dataset(self.dataset, save_path=gamma_path)
            else:
                loss_functions[name] = AVAILABLE_LOSSES[name]()
        return loss_functions

    def check_loss_weights(self) -> None:
        """
        Check the variables, names and weights of the loss terms.

        Raises
        ------
        ValueError
            If a variable or loss name is unknown, no loss term has a positive weight, or ``asymmetric_mae`` is
            configured for a variable other than ``pr``.
        """
        variable_weights = self.config.loss.variables or {}
        unknown_variables = set(variable_weights) - set(self.config.data.crcm_variables)
        if unknown_variables:
            raise ValueError(f"loss.variables has variables not in data.crcm_variables: {sorted(unknown_variables)}")
        for location, weights in [("loss.default", self.config.loss.default)] + [
            (f"loss.variables['{name}']", weights) for name, weights in variable_weights.items()
        ]:
            unknown = set(weights) - set(AVAILABLE_LOSSES)
            if unknown:
                raise ValueError(
                    f"Unknown losses {sorted(unknown)} in {location}, available: {sorted(AVAILABLE_LOSSES)}."
                )
        resolved = self.resolved_loss_weights()
        if not any(weight > 0 for weights in resolved.values() for weight in weights.values()):
            raise ValueError("At least one loss term must have a positive weight in loss.default or loss.variables.")
        for variable_name, weights in resolved.items():
            if weights.get("asymmetric_mae", 0.0) > 0 and variable_name != "pr":
                raise ValueError(f"The asymmetric_mae loss is only supported for 'pr', not '{variable_name}'.")

    def check_target_normalization(self) -> None:
        """
        Check that the target normalization is compatible with the loss.

        Raises
        ------
        ValueError
            If the SSIM loss is used for a variable with a unit-only target normalization (``"celsius"`` or
            ``"mm_per_day"``), since SSIM assumes targets in [-1, 1], or if ``asymmetric_mae`` is used for ``pr``
            without the ``"mm_per_day"`` target normalization.
        """
        for variable_name, weights in self.resolved_loss_weights().items():
            mode = self.config.data.target_normalization.get(variable_name)
            if weights.get("ssim", 0.0) > 0 and mode is not None and is_unit_only_normalization(mode):
                raise ValueError(
                    f"The ssim loss of '{variable_name}' requires targets in [-1, 1], not a '{mode}' target "
                    "normalization."
                )
            if weights.get("asymmetric_mae", 0.0) > 0 and mode != "mm_per_day":
                raise ValueError(
                    f"The asymmetric_mae loss of '{variable_name}' requires the 'mm_per_day' target normalization, "
                    f"not '{mode or 'min_max'}'."
                )

    def resolved_loss_weights(self) -> dict[str, dict[str, float]]:
        """
        Get the loss weights of each CRCM variable.

        Returns
        -------
        dict[str, dict[str, float]]
            ``loss.variables`` for the variables listed in it, ``loss.default`` for the others.
        """
        variable_weights = self.config.loss.variables or {}
        return {name: variable_weights.get(name, self.config.loss.default) for name in self.config.data.crcm_variables}

    def training_loss_computation(
        self, target_data: torch.Tensor, output: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute training metrics for the CRCM emulator.

        The loss is the weighted mean over variables and loss terms, the sum of ``weight * loss`` divided by the sum of
        the weights.

        Parameters
        ----------
        target_data : torch.Tensor
            The ground truth target data.
        output : torch.Tensor
            The model output data.

        Returns
        -------
        (torch.Tensor, dict[str, torch.Tensor])
            A tuple containing the computed loss and a dictionary of detached scalar metric tensors, left on the
            device to avoid a GPU synchronization per metric (see ``metrics_to_floats``). It contains the total
            ``loss``, the contribution ``<name>_loss`` of each loss term to it, and the ``<variable>/<name>_loss``
            of each variable and term in use.
        """
        variables = self.config.data.crcm_variables
        resolved = self.resolved_loss_weights()
        total_weight = sum(weight for weights in resolved.values() for weight in weights.values())
        metrics: dict[str, torch.Tensor] = {}
        terms = []
        for name in AVAILABLE_LOSSES:
            weights = torch.tensor([resolved[variable].get(name, 0.0) for variable in variables], device=output.device)
            if not (weights > 0).any():
                continue
            per_variable = cast(Loss, self.loss_functions[name]).per_variable(output, target_data)
            for variable, value, weight in zip(variables, per_variable.detach(), weights, strict=True):
                if weight > 0:
                    metrics[f"{variable}/{name}_loss"] = value
            term = (per_variable * weights).sum() / total_weight
            metrics[f"{name}_loss"] = term.detach()
            terms.append(term)
        loss = torch.stack(terms).sum()
        metrics["loss"] = loss.detach()
        return loss, metrics

    def forward_batch(self, item: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Move a batch to the device and run the UNet on it.

        Parameters
        ----------
        item : dict[str, torch.Tensor]
            A batch of data.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            The input, target and output tensors of the batch.
        """
        input_data = item["input_first_block"].to(self.config.training.device)
        target_data = item["target"].to(self.config.training.device)
        linear_data = self.date_encoding(
            item["month"].to(self.config.training.device), item["day"].to(self.config.training.device)
        )
        if self.config.data.emission_names:
            gases = torch.vstack([item[name] for name in self.config.data.emission_names]).T
            linear_data = torch.cat([linear_data, gases.to(self.config.training.device)], dim=1)
        output = self.models["UNet"](input_data, x_linear=linear_data.float())
        return input_data, target_data, output

    def training_step(self, item: dict[str, torch.Tensor], epoch: int) -> None:
        """
        Perform a single training step.

        Parameters
        ----------
        item : dict[str, torch.Tensor]
            A batch of training data.
        epoch : int
            The current epoch number.

        Notes
        -----
        This function is responsible for calling all relevant loss.backward() and optimizer.step().
        """
        input_data, target_data, output = self.forward_batch(item)
        self.output_training_figures(input_data=input_data, target_data=target_data, output_data=output)
        loss, metrics = self.training_loss_computation(target_data, output)
        loss.backward()
        self.optimizers["UNet"].step()
        self.metrics.add_concurrent_values(None, metrics_to_floats(metrics))

    # def process_batch_metric(
    #     self,
    #     metrics: dict[str, Any],
    #     metric_config: BaseMetricConfig,
    #     metric_fn: Any,
    #     metric_kwargs: dict[str, torch.Tensor],
    #     variable_names: list[str] | None = None,
    # ) -> bool:
    #     """
    #     Process a metric for a batch.

    #     Parameters
    #     ----------
    #     metrics : dict[str, Any]
    #         Dictionary to store the computed metrics. Modified in-place by this function.
    #     metric_config : BaseMetricConfig
    #         Configuration object for the metric.
    #     metric_fn : Any
    #         Function to compute the metric.
    #     metric_kwargs : dict[str, torch.Tensor]
    #         Keyword arguments to pass to the metric function.
    #     variable_names : list[str], optional
    #         List of variable names corresponding to the metric values.

    #     Returns
    #     -------
    #     bool
    #         True if the metric was processed, False if it was skipped due to shared running state.
    #     """
    #     variable_names = variable_names or []
    #     allow_per_batch_evaluation = getattr(metric_fn, "allow_per_batch_evaluation", True)
    #     shared_name = getattr(metric_fn, "shared_running_state_name", None)
    #     if shared_name is not None and shared_name in metrics:
    #         # already computed for this shared running state, skip processing
    #         metrics[metric_config.unique_string()] = shared_name
    #         return False
    #     batch_metric_values = metric_fn(**metric_kwargs)
    #     if allow_per_batch_evaluation:
    #         metrics.update(per_variable_metrics(metric_config, batch_metric_values, variable_names))
    #     elif shared_name is not None:
    #         self.metric_config_mapping[shared_name] = metric_config
    #         metrics[shared_name] = batch_metric_values
    #         # Consider creating a ConsolidationPlaceholder(shared_name) class to make this more explicit.
    #         metrics[metric_config.unique_string()] = shared_name  # Placeholder for consolidation
    #     else:
    #         metrics[metric_config.unique_string()] = batch_metric_values
    #     return True

    def evaluation_step(
        self,
        item: dict[str, torch.Tensor],
        metric_configs: list[BaseMetricConfig] | None = None,
        custom_metrics: list[dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the losses and the given metrics on a batch and fold them into the running statistics.

        Losses are computed on the normalized target and output. Metrics are computed on the denormalized (physical
        units) ones, and reported for each variable (``<variable>/<metric>``).

        Parameters
        ----------
        item : dict[str, torch.Tensor]
            A batch of data.
        metric_configs : list[BaseMetricConfig], optional
            List of metric configuration objects to compute for this batch.
        custom_metrics : list[dict[str, Any]], optional
            List of custom metric functions to compute for this batch.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            The input, target and output tensors of the batch.
        """
        metric_configs = metric_configs or []
        custom_metrics = custom_metrics or []
        # Ensure that metric config mapping includes non-config metrics
        self.metric_config_mapping = crcm_emulator_metrics_mapping(
            self.config, metric_configs + [x["config"] for x in custom_metrics]
        )
        input_data, target_data, output = self.forward_batch(item)
        _, metrics = self.training_loss_computation(target_data, output)
        if metric_configs or custom_metrics:
            metric_functions = build_metrics(metric_configs)
            variable_names = self.config.data.crcm_variables
            target_physical = denormalize_crcm(target_data, variable_names, self.config.data.target_normalization)
            output_physical = denormalize_crcm(output, variable_names, self.config.data.target_normalization)
            for config in metric_configs:
                _ = process_batch_metric(
                    metrics,
                    config,
                    metric_functions[config.to_key()],
                    {"target_data": target_physical, "output": output_physical},
                    variable_names=variable_names,
                    metric_config_mapping=self.metric_config_mapping,
                )
            for custom_metric in custom_metrics:
                _ = process_batch_metric(
                    metrics,
                    custom_metric["config"],
                    custom_metric["function"],
                    {"target_data": target_physical, "output": output_physical},
                    variable_names=variable_names,
                    metric_config_mapping=self.metric_config_mapping,
                )
        self.running_consolidation(metrics, self.metric_config_mapping, batch_size=input_data.shape[0])
        return input_data, target_data, output

    def validation_step(self, item: dict[str, torch.Tensor]) -> None:
        """
        Perform a single validation step.

        Parameters
        ----------
        item : dict[str, torch.Tensor]
            A batch of validation data.
        """
        first_batch = not self.running_validation_metrics.running_metrics
        input_data, target_data, output = self.evaluation_step(item, self.config.training.validation_metrics)
        if self.experiment_logger.experiment is not None and first_batch:
            # first item of the first validation batch, the same sample every epoch
            self.validation_figure_data = (
                input_data[0, : len(self.config.data.gcm_variables)].detach().cpu().numpy(),
                target_data[0].detach().cpu().numpy(),
                output[0].detach().cpu().numpy(),
            )

    def evaluate(
        self,
        data_loader: td.DataLoader[Any],
        desc: str = "Evaluation",
        prediction_writer: PredictionZarrWriter | None = None,
        evaluation_metrics: list[BaseMetricConfig] | None = None,
    ) -> dict[str, float]:
        """
        Evaluate the model on a dataset, e.g. the test data.

        Parameters
        ----------
        data_loader : td.DataLoader
            Data loader of the dataset to evaluate on.
        desc : str
            Description of the progress bar.
        prediction_writer : PredictionZarrWriter | None
            If given, the predictions (in physical units) are saved with it.
        evaluation_metrics : list[BaseMetricConfig] | None
            List of evaluation metrics to use. If None, the default metrics from the configuration are used.

        Returns
        -------
        dict[str, float]
            One consolidated value per metric over the whole dataset.
        """
        if evaluation_metrics is None:
            evaluation_metrics = self.config.inference.evaluation_metrics
        self.set_eval_mode()
        self.running_validation_metrics = RunningMetrics()
        with torch.no_grad():
            for item in tqdm(data_loader, desc=desc):
                _, _, output = self.evaluation_step(item, evaluation_metrics)
                if prediction_writer is not None:
                    prediction_writer.write(
                        list(item["simulation"]),
                        list(
                            zip(
                                item["year"].tolist(),
                                item["month"].tolist(),
                                item["day"].tolist(),
                                strict=True,
                            )
                        ),
                        denormalize_crcm(output, self.config.data.crcm_variables, self.config.data.target_normalization)
                        .cpu()
                        .numpy(),
                    )
        results = consolidation(
            self.running_validation_metrics,
            self.metric_config_mapping,
            list_of_variables=self.config.data.crcm_variables,
        )
        self.running_validation_metrics = RunningMetrics()
        dataset = cast(CRCMEmulatorDataset, data_loader.dataset)
        self.add_gcm_power_spectra(results=results, dataset=dataset, key=None)
        return results

    def evaluate_by_key(
        self,
        data_loaders: dict[str, td.DataLoader[Any]],
        desc: str = "Evaluation",
        prediction_writer: PredictionZarrWriter | None = None,
    ) -> dict[str, float]:
        """
        Evaluate the model on each dataset, e.g. the test periods, and report the metrics by key.

        Parameters
        ----------
        data_loaders : dict[str, td.DataLoader]
            Data loaders by key.
        desc : str
            Description of the progress bar.
        prediction_writer : PredictionZarrWriter | None
            If given, the predictions (in physical units) are saved with it.

        Returns
        -------
        dict[str, float]
            One consolidated value per metric and key, named ``<metric>_<key>`` (e.g. ``tas/rmse_historical``).
        """
        results: dict[str, float] = {}
        for key, data_loader in data_loaders.items():
            key_results = self.evaluate(data_loader, desc=f"{desc} {key}", prediction_writer=prediction_writer)
            results.update({f"{name}_{key}": value for name, value in key_results.items()})
        return results

    def add_gcm_power_spectra(self, results: dict[str, Any], dataset: CRCMEmulatorDataset, key: str | None) -> None:
        """
        Append the GCM power as a fourth column to each power spectrum of ``results``, in place.

        Parameters
        ----------
        results : dict[str, Any]
            Consolidated results of one period, by metric name without the period key.
        dataset : CRCMEmulatorDataset
            Dataset of the period. Its raw GCM zarr is read on the same days as the model's series.
        key : str | None
            Period key, used to cache the GCM spectrum. None disables the cache.

        Notes
        -----
        The GCM cells are the cells under the kept pixels, each counted once. The GCM is read from the zarr before any
        normalization, so it is in physical units whatever the target normalization. The spatial GCM spectrum uses
        the GCM spacing (``grid_spacing_km * coarsen_factor``), so its rows are the first rows of the target's; the
        rows past the GCM Nyquist wavenumber are NaN.
        """
        coarsen_factor = cast(int, self.config.data.coarsen_factor)
        for name, value in list(results.items()):
            config = self.metric_config_mapping.get(name)
            spectrum_configs = (TemporalPowerSpectrumConfig, SpatialPowerSpectrumConfig)
            if not isinstance(config, spectrum_configs) or not isinstance(value, torch.Tensor):
                continue
            cache_name = f"{name}_{key}"
            gcm_power = None
            if key is not None:
                gcm_power = self.gcm_power_spectra.get(cache_name)
            if gcm_power is None:
                variable = name.split("/")[0]
                gcm_units = cmip6_variables[variable].units
                crcm_units = crcm_variables[variable].units
                if gcm_units != crcm_units:
                    logger.warning("No GCM curve for %s: GCM units %s, CRCM units %s.", name, gcm_units, crcm_units)
                    continue
                i_stop = self.config.data.tile_size
                j_stop = self.config.data.tile_size
                if config.box_end is not None:
                    i_stop = config.box_end[0] + 1
                    j_stop = config.box_end[1] + 1
                box_edges = (config.box_start[0], config.box_start[1], i_stop, j_stop)
                is_aligned = all(edge % coarsen_factor == 0 for edge in box_edges)
                if isinstance(config, SpatialPowerSpectrumConfig) and not is_aligned:
                    logger.warning(
                        "No GCM curve for %s: box not aligned to the GCM cells (coarsen factor %d).",
                        name,
                        coarsen_factor,
                    )
                    continue
                # The spatial spectrum keeps every pixel, so it reads every cell under the box.
                stride = 1
                if isinstance(config, TemporalPowerSpectrumConfig):
                    stride = config.stride
                cells_i = np.unique(np.arange(config.box_start[0], i_stop, stride) // coarsen_factor)
                cells_j = np.unique(np.arange(config.box_start[1], j_stop, stride) // coarsen_factor)
                series = read_gcm_cells(dataset=dataset, variable=variable, cells_i=cells_i, cells_j=cells_j)
                if series is None:
                    logger.warning("No GCM curve for %s: %s is missing from a GCM zarr of the period.", name, variable)
                    continue
                if isinstance(config, TemporalPowerSpectrumConfig):
                    pixel_series = series.reshape(series.shape[0], -1, 1)
                    gcm_power = mean_power_spectrum(pixel_series)[:, 1]
                else:
                    gcm_spacing_km = config.grid_spacing_km * coarsen_factor
                    gcm_wavenumbers, psd = radial_power_spectrum(fields=series, grid_spacing_km=gcm_spacing_km)
                    nb_of_gcm_rows = gcm_wavenumbers.shape[0]
                    model_wavenumbers = value[:nb_of_gcm_rows, 0].cpu().double()
                    same_bins = nb_of_gcm_rows <= value.shape[0] and torch.allclose(
                        gcm_wavenumbers.double(), model_wavenumbers, rtol=1e-4
                    )
                    if not same_bins:
                        logger.warning("No GCM curve for %s: GCM wavenumbers differ from the model's.", name)
                        continue
                    # The model's rows go to the target's Nyquist; the GCM ones stop at its own.
                    gcm_power = torch.full((value.shape[0],), torch.nan, dtype=psd.dtype)
                    gcm_power[:nb_of_gcm_rows] = psd.mean(dim=0)
            if key is not None:
                self.gcm_power_spectra[cache_name] = gcm_power
            if gcm_power.shape[0] != value.shape[0]:
                logger.warning(
                    "No GCM curve for %s: %d GCM frequencies, %d model frequencies.",
                    name,
                    gcm_power.shape[0],
                    value.shape[0],
                )
                continue
            gcm_column = gcm_power[:, None].to(device=value.device, dtype=value.dtype)
            results[name] = torch.cat([value, gcm_column], dim=1)

    def running_consolidation(
        self,
        metrics: dict[str, torch.Tensor],
        configs: dict[str, BaseMetricConfig],
        batch_size: int,
    ) -> None:
        """
        Fold the metrics of one validation batch into the running statistics.

        Parameters
        ----------
        metrics : dict[str, torch.Tensor]
            Scalar metric tensors of the batch, possibly on the GPU.
        configs : dict[str, BaseMetricConfig]
            Metric configurations by unique string.
        batch_size : int
            Number of samples in the batch.

        Notes
        -----
        Called after every validation step, while the batch is still in memory.
        """
        running_consolidation(self.running_validation_metrics, metrics, configs, batch_size)

    def consolidation(self, key: str = "") -> None:
        """
        Consolidate the running statistics into one value per metric in ``self.validation_metrics``.

        Parameters
        ----------
        key : str
            Key of the validation period, appended to the metric names (``<metric>_<key>``) when given.

        Notes
        -----
        Called at the end of the validation (or test) loop.
        """
        if not self.running_validation_metrics.running_metrics:
            return
        consolidated = consolidation(
            self.running_validation_metrics,
            self.metric_config_mapping,
            list_of_variables=self.config.data.crcm_variables,
        )
        self.running_validation_metrics = RunningMetrics()
        # without a validation period there is no dataset to read the GCM curve from
        if key in self.validation_data_loaders:
            validation_dataset = cast(CRCMEmulatorDataset, self.validation_data_loaders[key].dataset)
            self.add_gcm_power_spectra(results=consolidated, dataset=validation_dataset, key=key)
        suffix = f"_{key}" if key else ""
        single_values_metrics = {
            f"{name}{suffix}": value for name, value in consolidated.items() if isinstance(value, (float, int))
        }
        self.validation_metrics.add_concurrent_values(None, single_values_metrics)
        self.validation_diagnostics.update(
            {f"{name}{suffix}": value for name, value in consolidated.items() if not isinstance(value, (float, int))}
        )

    def validation_loop(self, epoch: int) -> None:
        """
        Perform the validation loop over each validation dataset, by key of ``data.validation_periods``.

        Parameters
        ----------
        epoch : int
            The current epoch number.

        Notes
        -----
        Metrics are consolidated by key, e.g. ``validation_loss_historical``. ``validation_loss``, the sample-weighted
        mean of the losses over the keys, is the monitored metric.
        """
        self.set_eval_mode()
        self.validation_metrics = MultiTimeseries()
        if not self.validation_data_loaders:
            raise ValueError("Validation data loaders are not set.")
        first_data_loader = self.validation_data_loader
        for key, data_loader in self.validation_data_loaders.items():
            self.running_validation_metrics = RunningMetrics()
            # _log_validation_step reports on the current data loader
            self.validation_data_loader = data_loader
            for i, item in enumerate(tqdm(data_loader, desc=f"Validation {key} epoch {epoch}", leave=False)):
                self.validation_step(item)
                self._log_validation_step(i=i + 1, identifier=f"end_of_validation_step_epoch_{epoch}", inline=False)
            self.consolidation(key)
        self.validation_data_loader = first_data_loader
        self.validation_consolidate()
        self.update_validation_metrics(epoch=epoch)
        self.log_validation_metrics_to_experiment(epoch=epoch)

    def _log_validation_step(self, i: int, identifier: str, inline: bool = True) -> None:
        """
        Log the progress of the validation loop, without metric values, which stay on the device until the end.

        Parameters
        ----------
        i : int
            The current iteration index.
        identifier : str
            The identifier for the logger.
        inline : bool
            Unused, kept for compatibility with the base class.
        """
        if self.validation_data_loader is None:
            raise ValueError("Validation data loader is not specified.")
        progress_logger.info(
            "Iteration: #%s/%s (Epoch %s)",
            i,
            len(self.validation_data_loader),
            self.epoch_counter + 1,
            block_short_repetition_delay=next(self.validation_logging_frequency_sequence),
            identifier=identifier,
            expected_nb_of_calls=len(self.validation_data_loader),
            add_eta=True,
        )

    def validation_consolidate(self) -> None:
        """
        Consolidate validation metrics into aggregates.

        Notes
        -----
        This function should update self.metrics with consolidated validation metrics
        e.g. self.metrics.add_concurrent_values(self.metrics.last_time(), dict_of_aggregates)
        """
        keys = list(self.validation_data_loaders)
        weights = [len(cast(Sized, self.validation_data_loaders[key].dataset)) for key in keys]
        losses = [self.validation_metrics[f"loss_{key}"].values[-1] for key in keys]
        validation_loss = float(np.average(losses, weights=weights))
        self.validation_metrics.add_concurrent_values(None, {"loss": validation_loss})
        self.metrics.add_concurrent_values(self.metrics.last_time(), {"validation_loss": validation_loss})
        self.output_validation_figures()

    def config_dict(self) -> dict[str, Any]:
        """
        Get the full training configuration to log to the experiment tracker.

        Returns
        -------
        dict
            A dictionary representation of the CRCM emulator configuration, excluding the
            ``logger`` field (which may contain sensitive credentials such as the Comet ML
            API key).
        """
        config: dict[str, Any] = self.config.model_dump(mode="json", exclude={"logger"})
        return config

    def experiment_parameters(self) -> dict[str, Any]:
        """
        Get the training configuration to log to Comet ML.

        Returns
        -------
        dict
            The configuration excluding ``logger``, with dictionary-valued fields (e.g.
            ``analysis.surface_variables``) serialized to JSON strings so each is logged as a single parameter.
        """
        return config_to_experiment_parameters(self.config, exclude={"logger"})

    def results_dict(self) -> dict[str, Any]:
        """
        Get a dictionary of the training results.

        Returns
        -------
        dict
            A dictionary containing training results such as start and end dates, elapsed time,
            number of parameters, number of epochs, number of iterations, best validation metrics, and the
            full configuration under ``config`` (excluding ``logger``).
        """
        results = super().results_dict()
        results["config"] = self.config_dict()
        return results

    def train_loop(self, epoch: int) -> None:
        """
        Perform a full training loop for one epoch.

        Parameters
        ----------
        epoch : int
            The current epoch number.

        Notes
        -----
        With ``training.seed``, the data loader generator is reseeded from the seed and the epoch, so the shuffling
        order of an epoch does not depend on the other consumers of the global random number generators, and a
        resumed run shuffles like an uninterrupted one.
        """
        seed = self.config.training.seed
        if seed is not None and self.train_generator is not None:
            self.train_generator.manual_seed(seed + epoch)
        super().train_loop(epoch)

    def training_loop(self, test: bool = False) -> None:
        """
        Execute the main training loop for the model.

        Parameters
        ----------
        test : bool
            Whether to evaluate the best model on the test data once training is done (see ``test``).

        Notes
        -----
        Trains until ``training.nb_of_epochs`` epochs are completed in total, so a trainer whose state was
        restored with ``load_state`` only trains the remaining epochs, or until early stopping is triggered
        (``training.early_stopping_patience``).
        """
        self.score_interpolation_baseline()
        for _ in range(self.epoch_counter, self.config.training.nb_of_epochs):
            self(epoch=self.epoch_counter + 1, device=self.config.training.device)
            if self.early_stopping_triggered:
                break
        if test:
            self.test()
        self.close()

    def test(self) -> dict[str, float]:
        """
        Evaluate the model once on the test data, and log the metrics to Comet ML.

        The best checkpoint in ``paths.output`` is evaluated, or the current model if there is none. The metrics are
        ``inference.evaluation_metrics`` (in addition to the losses), logged by key of ``data.test_periods`` as e.g.
        ``tas/test_rmse_historical`` at the current step, along with ``test_checkpoint_epoch``, the epoch of the
        evaluated model.

        Returns
        -------
        dict[str, float]
            One consolidated value per metric and key (``<metric>_<key>``) over the test data, empty if there are no
            test data.
        """
        try:
            test_data_loaders = self.build_test_data_loaders()
        except ValueError as error:
            logger.warning("Model not tested: %s", error)
            return {}
        step, epoch = self.total_iterations, self.epoch_counter
        try:
            if self.config.paths.output is None:
                raise FileNotFoundError("paths.output is not set")
            self.load_state(self.config.paths.output, tag="best")
            self.to_device(self.config.inference.device or self.config.training.device)
        except FileNotFoundError:
            logger.warning("No best checkpoint found, testing the current model.")
        results = self.evaluate_by_key(test_data_loaders, desc="Test")
        self.experiment_logger.log_metrics(
            {**with_split(results, "test"), "test_checkpoint_epoch": self.epoch_counter}, step=step, epoch=epoch
        )
        logger.info("Test results (epoch %d): %s", self.epoch_counter, results)
        return results

    def score_interpolation_baseline(self) -> None:
        """
        Get the scores of the interpolation baseline on the validation data, and log them to Comet ML.

        Only done when ``training.log_interpolation_baseline`` is set and Comet ML logging is active. The scores are
        ``training.validation_metrics`` on the validation periods, logged as
        ``<variable>/interpolation_baseline_validation_<metric>_<key>``, next to the model's metrics (e.g.
        ``tas/interpolation_baseline_validation_rmse_historical`` next to ``tas/validation_rmse_historical``). They are
        read from the JSON file saved in ``paths.baselines_out_dirs.interpolation`` (e.g. by ``02_score_baselines.py``);
        if missing or incomplete, the precomputed baseline is scored and the JSON file is saved for the next training.
        If the baseline cannot be scored (no baseline zarr, missing days, no period), it is skipped with a warning; the
        baseline is never computed here.
        """
        self.interpolation_baseline_metrics = {}
        if not self.config.training.log_interpolation_baseline:
            return
        if self.experiment_logger.experiment is None:
            logger.warning("Interpolation baseline not scored: Comet ML logging is disabled")
            return
        if not self.config.paths.baselines_out_dirs.get("interpolation"):
            logger.warning("Interpolation baseline not scored: no paths.baselines_out_dirs.interpolation in config")
            return
        baseline = InterpolationBaseline(self.config)
        split, metric_configs = "validation", self.config.training.validation_metrics
        results = baseline.load_results(metric_configs, split)
        if results is not None:
            logger.info("Interpolation baseline %s scores read from %s", split, baseline.results_json_path(split))
        else:
            results = self._score_interpolation_baseline_split(baseline, metric_configs, split)
        if results:
            self.interpolation_baseline_metrics.update(with_split(results, f"interpolation_baseline_{split}"))
        self.log_interpolation_baseline_metrics(epoch=self.epoch_counter)

    def _score_interpolation_baseline_split(
        self, baseline: InterpolationBaseline, metric_configs: list[BaseMetricConfig], split: str
    ) -> dict[str, float]:
        """
        Score the precomputed interpolation baseline on a data split, and save the scores for the next training.

        Parameters
        ----------
        baseline : InterpolationBaseline
            The interpolation baseline.
        metric_configs : list[BaseMetricConfig]
            List of metric configurations to use for scoring.
        split : str
            Either "test" or "validation".

        Returns
        -------
        dict[str, float]
            The scores by name (``<variable>/<metric>_<key>``), empty if the baseline cannot be scored.
        """
        missing = [
            str(path)
            for path in (baseline.baseline_zarr_path(x) for x in self.config.preprocessing.simulations)
            if not path.is_dir()
        ]
        if not self.config.preprocessing.simulations or missing:
            logger.warning("Interpolation baseline not scored, missing: %s", ", ".join(missing) or "simulations")
            return {}
        logger.warning("No saved interpolation baseline %s scores, scoring the baseline", split)
        try:
            results = baseline.evaluate(metric_configs, split=split)
        except (KeyError, RuntimeError, ValueError) as error:
            logger.warning("Interpolation baseline not scored on the %s data: %s", split, error)
            return {}
        try:
            baseline.save_results(results, split)
        except OSError as error:
            logger.warning("Interpolation baseline %s scores not saved: %s", split, error)
        return single_valued_results(results)

    def log_interpolation_baseline_metrics(self, epoch: int) -> None:
        """
        Log the interpolation baseline metrics at the current step, so that they form a constant line in Comet ML.

        Parameters
        ----------
        epoch : int
            The current epoch number.
        """
        if self.interpolation_baseline_metrics:
            self.experiment_logger.log_metrics(
                self.interpolation_baseline_metrics, step=self.total_iterations, epoch=epoch
            )

    def plot_data_transform(self, plot_data: Any, name: str) -> Any:
        """
        Transform the plot data before visualization, according to the result kind of its metric configuration.

        Parameters
        ----------
        plot_data : Any
            The raw plot data.
        name : str
            Name of the result, a key of ``metric_config_mapping``.

        Returns
        -------
        Any
            The transformed plot data, see ``diagnostic_plot_data``.
        """
        if isinstance(plot_data, torch.Tensor):
            plot_data = plot_data.numpy()
        result_kind = self.metric_config_mapping[name].result_kind
        transformed_data = diagnostic_plot_data(data=plot_data, result_kind=result_kind)
        return transformed_data

    def diagnostic_plot_kwargs(self, name: str, figure_type: str) -> dict[str, Any]:
        """
        Return keyword arguments for the diagnostic plot based on the metric name and figure type.

        Parameters
        ----------
        name : str
            The name of the metric.
        figure_type : str
            The type of the figure to be plotted.

        Returns
        -------
        dict[str, Any]
            A dictionary of keyword arguments for the diagnostic plot.
        """
        return diagnostic_plot_kwargs(name, figure_type)

    def log_validation_metrics_to_experiment(self, epoch: int) -> None:
        """
        Log the consolidated validation metrics, and the interpolation baseline metrics, to the experiment logger.

        Parameters
        ----------
        epoch : int
            The current epoch number.
        """
        super().log_validation_metrics_to_experiment(epoch)
        self.log_interpolation_baseline_metrics(epoch)

    def output_training_figures(
        self, input_data: torch.Tensor, target_data: torch.Tensor, output_data: torch.Tensor
    ) -> None:
        """
        Output training figures for visualization.

        Parameters
        ----------
        input_data : torch.Tensor
            The input data for the model.
        target_data : torch.Tensor
            The ground truth target data.
        output_data : torch.Tensor
            The model output data.
        """
        if self.experiment_logger.experiment is None:
            return
        figure_every_n_steps = self.config.training.figure_every_n_steps
        if figure_every_n_steps > 0 and self.total_iterations % figure_every_n_steps == 0:
            # plotting first batch item, logged under a single name so Comet ML shows a step slider
            figure = balanced_ml_sample_figure(
                input_data=input_data[0, : len(self.config.data.gcm_variables)].detach().cpu().numpy(),
                target_data=target_data[0, :, :, :].detach().cpu().numpy(),
                output_data=output_data[0, :, :, :].detach().cpu().numpy(),
                **self.figure_channel_names(),
            )
            self.experiment_logger.log_figure(figure, name="training_visualization", step=self.total_iterations)
            plt.close(figure)

    def figure_channel_names(self) -> dict[str, list[str]]:
        """
        Get the channel names to label the subplots of the visualization figures.

        Returns
        -------
        dict[str, list[str]]
            Names of the input, target and output channels. Mask channels are not visualized, only the normalized
            GCM variables are.
        """
        return {
            "input_names": list(self.config.data.gcm_variables),
            "target_names": list(self.config.data.crcm_variables),
            "output_names": list(self.config.data.crcm_variables),
        }

    def output_validation_figures(self) -> None:
        """
        Log the figure of the fixed validation sample to the experiment logger.

        Notes
        -----
        The figure is logged under a single name, at the current training iteration, so that Comet ML shows
        the same sample evolving across epochs with its step slider. Nothing is saved to disk.
        """
        if self.validation_figure_data is None:
            return
        input_data, target_data, output_data = self.validation_figure_data
        self.validation_figure_data = None
        figure = balanced_ml_sample_figure(input_data, target_data, output_data, **self.figure_channel_names())
        self.experiment_logger.log_figure(figure, name="validation_visualization", step=self.total_iterations)
        plt.close(figure)
