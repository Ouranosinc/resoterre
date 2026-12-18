"""
Train the CRCM emulator from a YAML configuration.

Run ``python scripts/crcm_emulator/03_train.py --config configs/crcm_emulator/crcm_emulator_cnrm_ssp245.yaml``
Training resumes from the latest checkpoint in ``paths.output`` when one exists. Use ``--resume best`` to resume
from the best checkpoint instead, or ``--resume none`` to always start from scratch. A resumed run keeps logging to the
Comet ML experiment whose key is stored in ``paths.output/comet_experiment_key.txt``. With ``--test``, the best
checkpoint is evaluated on ``data.test_periods`` once training is done. Use repeatable ``-o``/``--override`` flags
(e.g. ``-o optimizer.lr=1e-4 -o training.nb_of_epochs=30``) to override nested YAML fields from the command line.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from resoterre.pipelines.crcm_emulator.crcm_emulator_training import CRCMEmulatorTrainingFromConfig
from resoterre.pipelines.crcm_emulator.crcm_emulator_workflow import crcm_emulator_parse_config


COMET_KEY_FILE_NAME = "comet_experiment_key.txt"


def main(
    config_path: Path,
    resume: str = "latest",
    test: bool = False,
    overrides: Sequence[str] | None = None,
) -> None:
    """
    Train the CRCM emulator on preprocessed GCM and CRCM Zarr data.

    Parameters
    ----------
    config_path : Path
        Path to a CRCM emulator YAML configuration.
    resume : str
        Checkpoint to resume training from, "latest", "best" or "none". With "latest", training starts from
        scratch if no checkpoint exists yet.
    test : bool
        Evaluate the best checkpoint on the test periods once training is done, and log the results to Comet ML.
    overrides : Sequence[str], optional
        Override expressions of the form ``key.subkey=value`` applied to the YAML configuration.
    """
    config = crcm_emulator_parse_config(config_path, overrides=overrides)
    if config.paths.output is None:
        raise ValueError("Set paths.output in the training configuration.")
    if not config.preprocessing.simulations:
        raise ValueError("Set preprocessing.simulations to match the preprocessed Zarr data.")
    gcm_directory = config.preprocessing.gcm.path
    crcm_directory = config.preprocessing.crcm.path
    if gcm_directory is None or not gcm_directory.is_dir():
        raise ValueError(f"Set preprocessing.gcm.path to an existing Zarr directory: {gcm_directory}")
    if crcm_directory is None or not crcm_directory.is_dir():
        raise ValueError(f"Set preprocessing.crcm.path to an existing Zarr directory: {crcm_directory}")

    for simulation in config.preprocessing.simulations:
        name = "_".join(simulation)
        for label, directory, prefix in (
            ("preprocessing.gcm.path", gcm_directory, "crcm_emulator_input"),
            ("preprocessing.crcm.path", crcm_directory, "crcm_emulator_output"),
        ):
            zarr_path = directory / f"{prefix}_{name}.zarr"
            if not zarr_path.is_dir():
                raise ValueError(f"No Zarr data for {simulation} under {label}: {zarr_path} not found")

    output_directory = config.paths.output
    output_directory.mkdir(parents=True, exist_ok=True)
    # The Comet ML experiment is created with the trainer, before the checkpoint is loaded, so the key of the
    # experiment to continue is kept in its own file instead of in the checkpoint.
    comet_key_file = output_directory / COMET_KEY_FILE_NAME
    if resume != "none" and config.logger is not None and comet_key_file.is_file():
        experiment_key = comet_key_file.read_text().strip()
        logger_config = config.logger.model_copy(update={"experiment_key": experiment_key})
        config = config.model_copy(update={"logger": logger_config})
    trainer = CRCMEmulatorTrainingFromConfig(config)
    experiment = trainer.experiment_logger.experiment
    if experiment is not None and not trainer.experiment_logger.config.offline:
        comet_key_file.write_text(experiment.get_key())
    if len(trainer.dataset) == 0:
        raise ValueError("No training samples match training_periods and the selected variables.")
    if resume != "none":
        try:
            trainer.load_state(output_directory, tag=resume)
            print(f"Resuming from the {resume} checkpoint at epoch {trainer.epoch_counter}.")
        except FileNotFoundError:
            if resume == "best":
                raise
            print("No checkpoint found, training from scratch.")
    trainer.training_loop(test=test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="CRCM emulator YAML configuration")
    parser.add_argument(
        "--resume", choices=["latest", "best", "none"], default="latest", help="Checkpoint to resume from"
    )
    parser.add_argument(
        "--test", action="store_true", help="Evaluate the best checkpoint on the test periods after training"
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config field (repeatable, e.g. -o optimizer.lr=1e-4 -o training.nb_of_epochs=30)",
    )
    args = parser.parse_args()
    main(args.config, args.resume, args.test, overrides=args.override)
