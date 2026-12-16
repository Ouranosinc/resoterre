"""
Evaluate a trained CRCM emulator checkpoint on the validation data, and optionally on the test data.

Run ``python scripts/crcm_emulator/04_inference.py --config configs/crcm_emulator/crcm_emulator_cnrm_ssp245.yaml``

The checkpoint is evaluated on ``data.validation_periods`` with ``inference.evaluation_metrics``. With ``--test``, it is
also evaluated on ``data.test_periods`` with the same metrics. The results are saved to
``<experiment_name>_validation_results.json`` and ``<experiment_name>_test_results.json`` in ``paths.output``.
Two-dimensional metrics (e.g. ``bias_map``) are saved there too, as ``<experiment_name>_<split>_diagnostics.nc`` and,
for the metrics of ``plot.metric_mapping``, as PNG figures.

With ``--save-predictions``, the predictions (in physical units) are also saved in the format of the CRCM data, as one
zarr dataset per simulation, ``<experiment_name>_<gcm>_<scenario>_<member>.zarr`` in ``paths.output``, containing the
days of the evaluated periods (validation, and test with ``--test``). Predictions are not saved by default. Use
repeatable ``-o``/``--override`` flags (e.g. ``-o paths.output=/path/to/run -o experiment_name=my_run``) to override
nested YAML fields from the command line.
"""

import argparse
import json
from collections.abc import Sequence, Sized
from pathlib import Path
from typing import Any, cast

import torch.utils.data as td

from resoterre.pipelines.crcm_emulator.crcm_emulator_training import CRCMEmulatorTrainingFromConfig
from resoterre.pipelines.crcm_emulator.crcm_emulator_workflow import (
    crcm_emulator_metrics_mapping,
    crcm_emulator_parse_config,
)
from resoterre.pipelines.crcm_emulator.crcm_emulator_zarr import PredictionZarrWriter
from resoterre.pipelines.crcm_emulator.diagnostics_output import save_diagnostics


def evaluate_and_save(
    runner: CRCMEmulatorTrainingFromConfig,
    split: str,
    data_loaders: dict[str, td.DataLoader[Any]],
    output_directory: Path,
    prediction_writer: PredictionZarrWriter | None = None,
) -> None:
    """
    Evaluate the loaded checkpoint on the data loaders of a split, print the metrics and save them as JSON.

    Parameters
    ----------
    runner : CRCMEmulatorTrainingFromConfig
        Trainer with the checkpoint loaded.
    split : str
        Either "test" or "validation", used in the output file name.
    data_loaders : dict[str, td.DataLoader]
        Data loaders by key of the periods of the split.
    output_directory : Path
        Directory of the output file ``<experiment_name>_<split>_results.json``.
    prediction_writer : PredictionZarrWriter | None
        If given, the predictions are saved with it.
    """
    metric_mapping = crcm_emulator_metrics_mapping(runner.config)
    results = runner.evaluate_by_key(
        data_loaders,
        desc=split.capitalize(),
        prediction_writer=prediction_writer,
    )
    single_valued_results = {k: v for k, v in results.items() if isinstance(v, (int, float))}

    output_path = Path(output_directory, f"{runner.config.experiment_name}_{split}_results.json")
    with output_path.open("w") as f:
        json.dump(
            {
                "epoch": runner.epoch_counter,
                "nb_of_samples": {key: len(cast(Sized, loader.dataset)) for key, loader in data_loaders.items()},
                "metrics": single_valued_results,
            },
            f,
            indent=4,
        )
    print(json.dumps(single_valued_results, indent=4))
    print(f"{split.capitalize()} results saved to {output_path}")
    for path in save_diagnostics(results, output_directory, f"{runner.config.experiment_name}_{split}", metric_mapping):
        print(f"{split.capitalize()} diagnostic saved to {path}")


def main(
    config_path: Path,
    checkpoint: str = "latest",
    test: bool = False,
    save_predictions: bool = False,
    overrides: Sequence[str] | None = None,
) -> None:
    """
    Evaluate a trained CRCM emulator on the validation periods, and optionally on the test periods.

    Parameters
    ----------
    config_path : Path
        Path to the CRCM emulator YAML configuration used for training.
    checkpoint : str
        Checkpoint to evaluate, "latest" or "best".
    test : bool
        Also evaluate the checkpoint on the test periods.
    save_predictions : bool
        Save the predictions on the evaluated periods as zarr datasets in ``paths.output``.
    overrides : Sequence[str], optional
        Override expressions of the form ``key.subkey=value`` applied to the YAML configuration.
    """
    config = crcm_emulator_parse_config(config_path, overrides=overrides)
    output_directory = config.paths.output
    if output_directory is None:
        raise ValueError("Set paths.output to the directory containing the trained checkpoints.")
    if config.preprocessing.gcm.path is None or config.preprocessing.crcm.path is None:
        raise ValueError("Set preprocessing.gcm.path and preprocessing.crcm.path in the configuration.")
    # Disable Comet ML logging, nothing is being trained.
    config = config.model_copy(update={"logger": None})

    runner = CRCMEmulatorTrainingFromConfig(config)
    if not runner.validation_data_loaders:
        raise ValueError("No validation samples match data.validation_periods and the selected variables.")
    test_data_loaders = runner.build_test_data_loaders() if test else {}

    runner.load_state(output_directory, tag=checkpoint)
    runner.to_device(config.training.device)
    prediction_writer = None
    if save_predictions:
        if config.preprocessing.crcm.start_datetime is None or config.preprocessing.crcm.end_datetime is None:
            raise ValueError("Set preprocessing.crcm.start_datetime and end_datetime to save predictions.")
        prediction_writer = PredictionZarrWriter(
            output_directory=output_directory,
            prefix=config.experiment_name,
            start_datetime=config.preprocessing.crcm.start_datetime,
            end_datetime=config.preprocessing.crcm.end_datetime,
            variable_names=config.data.crcm_variables,
            institution=config.executing_institution,
            method="UNet",
            tile_size=config.data.tile_size,
            chunk_size=config.preprocessing.chunk_size,
        )
    evaluate_and_save(
        runner,
        "validation",
        runner.validation_data_loaders,
        output_directory,
        prediction_writer,
    )
    if test:
        evaluate_and_save(runner, "test", test_data_loaders, output_directory, prediction_writer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="CRCM emulator YAML configuration")
    parser.add_argument("--checkpoint", choices=["latest", "best"], default="best", help="Checkpoint to evaluate")
    parser.add_argument("--test", action="store_true", help="Also evaluate the checkpoint on the test periods")
    parser.add_argument(
        "--save-predictions", action="store_true", help="Save the predictions as zarr datasets in paths.output"
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config field (repeatable, e.g. -o paths.output=/path/to/run -o experiment_name=my_run)",
    )
    args = parser.parse_args()
    main(args.config, args.checkpoint, args.test, args.save_predictions, overrides=args.override)
