"""
Configuration models for resoterre.

All configuration classes are frozen pydantic models.
"""

from resoterre.config.base import BaseConfig, BasePlotConfig
from resoterre.config.crcm_emulator import (
    CRCMEmulatorConfig,
    CRCMEmulatorDebugConfig,
    CRCMEmulatorInferenceConfig,
    CRCMEmulatorLossConfig,
    CRCMEmulatorModelConfig,
    CRCMEmulatorPathsConfig,
    CRCMEmulatorTrainingConfig,
    ExperimentLoggerConfig,
)
from resoterre.config.data import (
    CRCMEmulatorAnalysisConfig,
    CRCMEmulatorDataConfig,
    CRCMEmulatorPreprocessingConfig,
    CRCMEmulatorSourcePreprocessingConfig,
)
from resoterre.config.downscaling import (
    HRDPSPreprocessingConfig,
    HRDPSToZarrConfig,
    RDPSPreprocessingConfig,
    RDPSToHRDPSConfig,
    RDPSToHRDPSDataConfig,
    RDPSToHRDPSDatasetConfig,
    RDPSToHRDPSDebugConfig,
    RDPSToHRDPSDiagnosticsConfig,
    RDPSToHRDPSInferenceConfig,
    RDPSToHRDPSInferenceSettingsConfig,
    RDPSToHRDPSLossConfig,
    RDPSToHRDPSModelConfig,
    RDPSToHRDPSOnDiskConfig,
    RDPSToHRDPSPathsConfig,
    RDPSToHRDPSPreprocessingConfig,
    RDPSToHRDPSTrainingConfig,
    UNetReconstructionRunnerConfig,
)
from resoterre.config.metrics import BaseMetricConfig, MetricConfig
from resoterre.config.ml import (
    DataLoaderConfig,
    DenseUNetConfig,
    LossPlotConfig,
    MachineLearningDataPlotConfig,
    NeuralNetworkLoopConfig,
    NeuralNetworksManagerConfig,
    OptimizerConfig,
    PurgeModelFilesConfig,
    UNetConfig,
)


__all__ = [
    "BaseConfig",
    "BaseMetricConfig",
    "BasePlotConfig",
    "CRCMEmulatorAnalysisConfig",
    "CRCMEmulatorConfig",
    "CRCMEmulatorDataConfig",
    "CRCMEmulatorDebugConfig",
    "CRCMEmulatorInferenceConfig",
    "CRCMEmulatorLossConfig",
    "CRCMEmulatorModelConfig",
    "CRCMEmulatorPathsConfig",
    "CRCMEmulatorPreprocessingConfig",
    "CRCMEmulatorSourcePreprocessingConfig",
    "CRCMEmulatorTrainingConfig",
    "DataLoaderConfig",
    "DenseUNetConfig",
    "ExperimentLoggerConfig",
    "HRDPSPreprocessingConfig",
    "HRDPSToZarrConfig",
    "LossPlotConfig",
    "MachineLearningDataPlotConfig",
    "MetricConfig",
    "NeuralNetworkLoopConfig",
    "NeuralNetworksManagerConfig",
    "OptimizerConfig",
    "PurgeModelFilesConfig",
    "RDPSPreprocessingConfig",
    "RDPSToHRDPSConfig",
    "RDPSToHRDPSDataConfig",
    "RDPSToHRDPSDatasetConfig",
    "RDPSToHRDPSDebugConfig",
    "RDPSToHRDPSDiagnosticsConfig",
    "RDPSToHRDPSInferenceConfig",
    "RDPSToHRDPSInferenceSettingsConfig",
    "RDPSToHRDPSLossConfig",
    "RDPSToHRDPSModelConfig",
    "RDPSToHRDPSOnDiskConfig",
    "RDPSToHRDPSPathsConfig",
    "RDPSToHRDPSPreprocessingConfig",
    "RDPSToHRDPSTrainingConfig",
    "UNetConfig",
    "UNetReconstructionRunnerConfig",
]
