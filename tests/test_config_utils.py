import json
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal

import pytest
import yaml
from pydantic import Field, ValidationError

from resoterre import config_utils
from resoterre.config import (
    BaseConfig,
    BaseMetricConfig,
    BasePlotConfig,
    CRCMEmulatorConfig,
    CRCMEmulatorInferenceConfig,
    CRCMEmulatorTrainingConfig,
    OptimizerConfig,
    RDPSToHRDPSConfig,
)
from resoterre.config.metrics import (
    BiasMapConfig,
    CCCConfig,
    MeanBiasConfig,
    RMSEConfig,
    SpatialPowerSpectrumConfig,
    SpatioTemporalDistributionConfig,
    TemporalPowerSpectrumConfig,
    TemporalQuantileBiasConfig,
    TemporalQuantileBiasMapConfig,
    WassersteinDistanceConfig,
)
from resoterre.config.metrics_climate import DaysAboveThresholdConfig, DaysAboveThresholdMapConfig
from resoterre.pipelines.crcm_emulator.crcm_emulator_training import CRCMEmulatorTrainingFromConfig
from resoterre.pipelines.crcm_emulator.crcm_emulator_workflow import crcm_emulator_parse_config


def test_config_from_yaml():
    class CustomConfig(BaseConfig):
        a: int
        b: str = "default"

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml") as tmp_file:
        yaml_content = {"a": 1, "b": "test"}
        tmp_file.write(yaml.dump(yaml_content))
        tmp_file.flush()
        config = config_utils.config_from_yaml(CustomConfig, tmp_file.name)
        assert config.a == 1
        assert config.b == "test"


def test_config_from_yaml_discriminated_union():
    class FixedConfig(BaseConfig):
        e: int

    class Custom1Config(BaseConfig):
        type: Literal["version_1"] = "version_1"
        a: int
        b: str = "default"

    class Custom2Config(BaseConfig):
        type: Literal["version_2"] = "version_2"
        d: float = 0.0

    class NestedConfig(BaseConfig):
        fixed: FixedConfig
        customs: dict[str, Annotated[Custom1Config | Custom2Config, Field(discriminator="type")]] = Field(
            default_factory=dict
        )
        c: float = 0.0

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml") as tmp_file:
        yaml_content: dict[str, Any] = {
            "fixed": {"e": 5},
            "customs": {
                "some_key": {"type": "version_1", "a": 1, "b": "test"},
                "other_key": {"type": "version_2", "d": 3.0},
            },
            "c": 2.0,
        }
        tmp_file.write(yaml.dump(yaml_content))
        tmp_file.flush()
        config = config_utils.config_from_yaml(NestedConfig, tmp_file.name)
        assert config.fixed.e == 5
        assert isinstance(config.customs["some_key"], Custom1Config)
        assert config.customs["some_key"].a == 1
        assert config.customs["some_key"].b == "test"
        assert isinstance(config.customs["other_key"], Custom2Config)
        assert config.customs["other_key"].d == 3.0
        assert config.c == 2.0


def test_config_from_yaml_rejects_unknown_keys():
    class CustomConfig(BaseConfig):
        a: int

    with pytest.raises(ValidationError):
        config_utils.config_from_yaml(CustomConfig, {"a": 1, "unknown": 2})


def test_config_is_frozen():
    config = OptimizerConfig()
    with pytest.raises(ValidationError):
        config.lr = 0.1  # type: ignore[misc,unused-ignore]


def test_optimizer_config():
    class OptimizersConfig(BaseConfig):
        optimizers: dict[str, OptimizerConfig]

    config = OptimizersConfig.model_validate(
        {"optimizers": {"a": {"optimizer_name": "Adam", "lr": 0.1}, "b": {"optimizer_name": "AdamW", "beta_1": 0.8}}}
    )
    assert config.optimizers["a"].optimizer_name == "Adam"
    assert config.optimizers["a"].lr == 0.1
    assert config.optimizers["b"].optimizer_name == "AdamW"
    assert config.optimizers["b"].beta_1 == 0.8
    with pytest.raises(ValidationError):
        OptimizersConfig.model_validate({"optimizers": {"a": {"optimizer_name": "SGD"}}})


def test_crcm_emulator_logger_config_from_yaml():
    config = config_utils.config_from_yaml(
        CRCMEmulatorConfig,
        {
            "experiment_name": "test",
            "data": {"training_periods": {"all": ["2000-01-01", "2000-12-31T23:00:00"]}},
            "logger": {"disabled": True, "tags": ["a"]},
        },
    )
    assert config.logger is not None
    assert config.logger.disabled
    assert config.logger.tags == ["a"]
    assert config.data.training_periods["all"][0].year == 2000


def test_crcm_emulator_nested_config_from_yaml():
    path_yaml = Path(__file__).parents[1] / "configs" / "crcm_emulator" / "crcm_emulator_cnrm_ssp245.yaml"
    config = crcm_emulator_parse_config(path_yaml)
    assert config.paths.output == Path("/Path/to/output")
    assert config.preprocessing.gcm.path == Path("/Path/to/preprocessed/gcm_preprocessing")
    assert config.preprocessing.crcm.variables == ["tas", "pr", "uas", "vas"]
    assert config.data.batch_size == 128
    assert config.data.emission_names == ["CO2", "CH4", "N2O", "CFC12", "CFC11_eq"]
    assert config.data.tile_size == 576
    assert config.data.coarsen_factor == 8
    assert config.model.depth == 3
    assert config.optimizer.optimizer_name == "AdamW"
    assert config.optimizer.lr == 3e-4
    assert config.data.target_normalization == {"tas": "z_score", "pr": "min_max"}
    assert config.data.prefetch_factor == 4
    assert config.loss.default == {"mse": 0.0, "mae": 1.0, "ssim": 0.0}
    assert config.training.nb_of_epochs == 20
    assert config.training.figure_every_n_steps == 100
    assert config.training.lr_warmup_steps == 50
    assert config.training.validation_metrics == [
        RMSEConfig(),
        CCCConfig(),
        WassersteinDistanceConfig(),
        BiasMapConfig(
            plot=BasePlotConfig(
                figure_type="nd_plot",
                figure_kwargs={"reverse_i": True, "cmap": "coolwarm", "symmetric": True, "show_range": True},
            )
        ),
        MeanBiasConfig(),
        TemporalQuantileBiasConfig(
            reservoir_size=1000,
            quantile=0.95,
        ),
        TemporalQuantileBiasMapConfig(
            reservoir_size=1000,
            quantile=0.95,
            plot=BasePlotConfig(
                figure_type="nd_plot",
                figure_kwargs={"reverse_i": True, "cmap": "coolwarm", "symmetric": True, "show_range": True},
            ),
        ),
        SpatioTemporalDistributionConfig(
            reservoir_size=1000,
            plot=BasePlotConfig(
                figure_type="violin_plot",
                figure_kwargs={"sampling_threshold": 5000},
            ),
        ),
        TemporalPowerSpectrumConfig(
            box_start=(250, 250),
            box_end=(329, 329),
            stride=4,
            plot=BasePlotConfig(figure_type="power_spectrum"),
        ),
        SpatialPowerSpectrumConfig(
            plot=BasePlotConfig(figure_type="power_spectrum", figure_kwargs={"domain": "spatial"}),
        ),
        DaysAboveThresholdConfig(threshold=303.15, variables=("tas",)),
        DaysAboveThresholdMapConfig(
            threshold=303.15,
            variables=("tas",),
            plot=BasePlotConfig(
                figure_type="nd_plot",
                figure_kwargs={"reverse_i": True, "cmap": "coolwarm", "symmetric": True, "show_range": True},
            ),
        ),
    ]
    assert config.inference.evaluation_metrics == [
        RMSEConfig(),
        CCCConfig(),
        WassersteinDistanceConfig(),
        BiasMapConfig(
            plot=BasePlotConfig(
                figure_type="nd_plot",
                figure_kwargs={"reverse_i": True, "cmap": "coolwarm", "symmetric": True, "show_range": True},
            )
        ),
        MeanBiasConfig(),
        TemporalQuantileBiasConfig(
            reservoir_size=1000,
            quantile=0.95,
        ),
        TemporalQuantileBiasMapConfig(
            reservoir_size=1000,
            quantile=0.95,
            plot=BasePlotConfig(
                figure_type="nd_plot",
                figure_kwargs={"reverse_i": True, "cmap": "coolwarm", "symmetric": True, "show_range": True},
            ),
        ),
        SpatioTemporalDistributionConfig(
            reservoir_size=1000,
            plot=BasePlotConfig(
                figure_type="violin_plot",
                figure_kwargs={"sampling_threshold": 5000},
            ),
        ),
        TemporalPowerSpectrumConfig(
            box_start=(250, 250),
            box_end=(329, 329),
            stride=4,
            plot=BasePlotConfig(figure_type="power_spectrum"),
        ),
        SpatialPowerSpectrumConfig(
            plot=BasePlotConfig(figure_type="power_spectrum", figure_kwargs={"domain": "spatial"}),
        ),
        DaysAboveThresholdConfig(threshold=303.15, variables=("tas",)),
        DaysAboveThresholdMapConfig(
            threshold=303.15,
            variables=("tas",),
            plot=BasePlotConfig(
                figure_type="nd_plot",
                figure_kwargs={"reverse_i": True, "cmap": "coolwarm", "symmetric": True, "show_range": True},
            ),
        ),
    ]
    assert config.training.device == "cuda"
    assert config.analysis.windows[1] == (datetime(2015, 1, 1), datetime(2100, 12, 31), "ssp245")
    assert config.analysis.surface_variables["tas"] == "ta"
    assert config.experiment_name == "cnrm-ssp245"
    assert CRCMEmulatorConfig().optimizer.lr == 3e-4
    with pytest.raises(ValidationError):
        CRCMEmulatorConfig.model_validate({"unet_depth": 2})

    config_dict = CRCMEmulatorTrainingFromConfig.config_dict(SimpleNamespace(config=config))  # type: ignore[arg-type]
    assert "logger" not in config_dict
    assert config_dict["model"]["depth"] == 3
    assert config_dict["optimizer"]["lr"] == 3e-4
    assert config_dict["paths"]["output"] == "/Path/to/output"
    json.dumps(config_dict)


@pytest.mark.parametrize(
    "path_yaml",
    [
        "configs/downscaling/downscaling_rdps_to_hrdps.yaml",
        "configs/downscaling/downscaling_rdps_to_hrdps_cwl.yaml",
        "examples/docker/downscaling_rdps_to_hrdps_docker.yaml",
    ],
)
def test_rdps_to_hrdps_config_from_yaml_is_strict(path_yaml):
    path_yaml = Path(__file__).parents[1] / path_yaml
    config = config_utils.config_from_yaml(RDPSToHRDPSConfig, path_yaml)
    assert config.metadata["framework"] == "pytorch"
    assert config.metadata["hrdps_i_0237_j_1568_grid_shape"] == {"rlat_size": 512, "rlon_size": 512}
    assert config.preprocessing.coarsen_factor == 4
    assert config.preprocessing.rdps.variables[0] == "TT_model_levels"
    assert config.data.hrdps_geophysical_variables == ["orog", "sftlf"]
    assert config.model.initial_nb_of_hidden_channels == 144
    assert config.training.optimizer.lr == 0.002
    assert config.training.nb_of_epochs == 0
    assert config.inference.model_path is not None

    yaml_dict = yaml.safe_load(path_yaml.read_text())
    yaml_dict["framework"] = yaml_dict["metadata"].pop("framework")
    with pytest.raises(ValidationError, match="framework"):
        RDPSToHRDPSConfig.model_validate(yaml_dict)


@pytest.mark.parametrize(
    "flat_key",
    [
        "path_output",
        "learning_rate",
        "rdps_variables_for_training",
        "inference_device",
        "use_flat_rdps_directory_structure",
    ],
)
def test_rdps_to_hrdps_config_rejects_flat_keys(flat_key):
    with pytest.raises(ValidationError, match=flat_key):
        RDPSToHRDPSConfig.model_validate({flat_key: None})


def test_apply_config_overrides_nested_types_and_immutability():
    base: dict[str, Any] = {
        "experiment_name": "base",
        "optimizer": {"lr": 3e-4, "weight_decay": 1e-3},
        "loss": {"default": {"mse": 0.0, "mae": 1.0}, "variables": None},
        "training": {"nb_of_epochs": 20, "early_stopping_patience": 5, "lr_scheduler": True},
    }
    updated = config_utils.apply_config_overrides(
        base,
        [
            "experiment_name=exp_1",
            "optimizer.lr=1e-4",
            "loss.default.mse=1.0",
            "loss.variables.pr.mae=2.0",
            "training.nb_of_epochs=30",
            "training.early_stopping_patience=null",
            "training.lr_scheduler=false",
            "data.crcm_variables=[tas, pr]",
        ],
    )
    # Original dictionary must not be mutated
    assert base["experiment_name"] == "base"
    assert base["loss"]["default"]["mse"] == 0.0
    assert base["loss"]["variables"] is None
    assert "data" not in base

    assert updated["experiment_name"] == "exp_1"
    assert updated["optimizer"]["lr"] == "1e-4" or updated["optimizer"]["lr"] == pytest.approx(1e-4)
    assert updated["loss"]["default"] == {"mse": 1.0, "mae": 1.0}
    assert updated["loss"]["variables"] == {"pr": {"mae": 2.0}}
    assert updated["training"]["nb_of_epochs"] == 30
    assert updated["training"]["early_stopping_patience"] is None
    assert updated["training"]["lr_scheduler"] is False
    assert updated["data"]["crcm_variables"] == ["tas", "pr"]


@pytest.mark.parametrize(
    "bad_override",
    [
        "no_equals_sign",
        "=value",
        ".leading.dot=1",
        "trailing.dot.=1",
        "double..dot=1",
        "optimizer.lr.nested=1",
        "data.crcm_variables=[unclosed",
    ],
)
def test_apply_config_overrides_rejects_invalid_input(bad_override):
    base: dict[str, Any] = {"optimizer": {"lr": 3e-4}}
    with pytest.raises(ValueError):
        config_utils.apply_config_overrides(base, [bad_override])


def test_crcm_emulator_parse_config_with_overrides():
    path_yaml = Path(__file__).parents[1] / "configs" / "crcm_emulator" / "crcm_emulator_cnrm_ssp245.yaml"
    config = crcm_emulator_parse_config(
        path_yaml,
        overrides=[
            "experiment_name=lr_sweep_1e4",
            "paths.output=/Path/to/lr_sweep_1e4",
            "optimizer.lr=1e-4",
            "loss.default={mse: 1.0, mae: 0.1, ssim: 0.0}",
            "training.nb_of_epochs=5",
            "training.early_stopping_patience=null",
            "data.target_normalization.tas=min_max",
        ],
    )
    assert config.experiment_name == "lr_sweep_1e4"
    assert config.logger is not None
    assert config.logger.experiment_name == "lr_sweep_1e4"
    assert config.paths.output == Path("/Path/to/lr_sweep_1e4")
    assert config.optimizer.lr == pytest.approx(1e-4)
    assert config.loss.default == {"mse": 1.0, "mae": 0.1, "ssim": 0.0}
    assert config.training.nb_of_epochs == 5
    assert config.training.early_stopping_patience is None
    assert config.data.target_normalization == {"tas": "min_max", "pr": "min_max"}

    # Overrides also work when starting from an already-parsed CRCMEmulatorConfig
    re_overridden = crcm_emulator_parse_config(config, overrides=["training.nb_of_epochs=12"])
    assert re_overridden.training.nb_of_epochs == 12
    assert config.training.nb_of_epochs == 5


def test_crcm_emulator_parse_config_rejects_unknown_override_key():
    path_yaml = Path(__file__).parents[1] / "configs" / "crcm_emulator" / "crcm_emulator_cnrm_ssp245.yaml"
    with pytest.raises(ValidationError):
        crcm_emulator_parse_config(path_yaml, overrides=["optimizer.learning_rate=1e-4"])


def test_crcm_emulator_config_round_trips_through_model_dump():
    path_yaml = Path(__file__).parents[1] / "configs" / "crcm_emulator" / "crcm_emulator_cnrm_ssp245.yaml"
    config = crcm_emulator_parse_config(path_yaml)
    dumped = config.model_dump()
    round_tripped = CRCMEmulatorConfig.model_validate(dumped)
    assert round_tripped == config


# Values for the fields a metric config requires, so every registered metric can be built with defaults otherwise.
METRIC_REQUIRED_ARGS = {"quantile": 0.9, "reservoir_size": 100, "threshold": 303.15}


@pytest.mark.parametrize("metric_name", sorted(BaseMetricConfig._registry))
def test_every_registered_metric_keeps_its_fields_through_model_dump(metric_name):
    metric_cls = BaseMetricConfig._registry[metric_name]
    kwargs: dict[str, Any] = {}
    for field_name, field in metric_cls.model_fields.items():
        if field.is_required() and field_name != "name":
            kwargs[field_name] = METRIC_REQUIRED_ARGS[field_name]
    metric = metric_cls(**kwargs)
    training = CRCMEmulatorTrainingConfig(validation_metrics=[metric])
    inference = CRCMEmulatorInferenceConfig(evaluation_metrics=[metric])

    dumped_training = training.model_dump()
    dumped_inference = inference.model_dump()

    assert dumped_training["validation_metrics"][0] == metric.model_dump()
    assert dumped_inference["evaluation_metrics"][0] == metric.model_dump()
    assert CRCMEmulatorTrainingConfig.model_validate(dumped_training) == training
    assert CRCMEmulatorInferenceConfig.model_validate(dumped_inference) == inference
