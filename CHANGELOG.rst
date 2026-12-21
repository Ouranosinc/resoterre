=========
Changelog
=========


`Unreleased <https://github.com/Ouranosinc/resoterre>`_ (latest)
----------------------------------------------------------------

Contributors: Francis Charette-Migneault (:user:`fmigneault`), Blaise Gauvin St-Denis (:user:`bstdenis`), Hager Radi (:user:`hager.radi`), Christina Isaicu (:user:`cisaic`), Aldo Zaimi (:user:`aldoz-mila`)

Changes
^^^^^^^
* Add a ``spatial_power_spectrum`` metric: radially averaged spatial power spectra of target, prediction and GCM (:issue:`216`, :pull:`263`).
* Save every power spectrum result as a ``.npy`` file next to its figure in ``04_inference.py`` and ``02_score_baselines.py`` (:issue:`261`, :pull:`263`).
* Add spatio-temporal distribution metric (:issue:`197`, :pull:`238`)
* Add support for shared running validation state across metrics (:pull:`238`)
* Add a ``temporal_power_spectrum`` metric comparing target, prediction and GCM power over a box of pixels, plotted on log-log axes (:issue:`196`, :pull:`253`).
* Keep logging to the same Comet ML experiment when CRCM emulator training is resumed. (:pull:`253`)
* Fix ``model_dump()`` dropping metric subclass fields (e.g. ``threshold``) from ``validation_metrics`` and ``evaluation_metrics`` (:pull:`253`).
* Close validation metric figures after logging them to Comet ML, fixing a memory leak and the "More than 20 figures have been opened" warning during training (:pull:`253`).
* Add ``AsymmetricMAELoss`` (``asymmetric_mae``) for CRCM emulator precipitation training (requiring ``mm_per_day`` target normalization) with automatic per-pixel Gamma parameter fitting and NetCDF caching via ``loss.gamma_params_path``. (:issue:`230`, :pull:`252`).
* Add repeatable ``-o``/``--override key.path=value`` CLI config overrides to CRCM emulator ``03_train.py`` and ``04_inference.py`` via ``apply_config_overrides`` in ``resoterre.config_utils``. (:issue:`249`, :pull:`251`).
* Update CRCM emulator default configuration values based on the first round of ablations. (:pull:`247`).
* Step learning rate schedulers per training step instead of per epoch (replacing ``training.lr_warmup_epochs`` with ``training.lr_warmup_steps``), lower the default CRCM emulator learning rate to ``3e-4`` (based on first ablations), and also logging the learning rate at each training step. (:issue:`241`, :pull:`244`).
* Update preprocessing path naming conventions from being keyed by experiment-name to model-scenario. (:pull:`#213`)
* Change Python requirement to ``>=3.12.0``. (:pull:`#212`)
* Change default Comet ML image format to PNG. (:pull:`#212`)
* Move the CRCM emulator losses to ``resoterre.pipelines.crcm_emulator.losses`` (``mse``, ``mae`` and ``ssim``, registered in ``AVAILABLE_LOSSES``), configured by name with per-variable weights in ``loss.default`` and ``loss.variables`` instead of ``loss.mse_weight`` and ``loss.ssim_weight``, and logged per variable (e.g. ``tas/mse_loss``). Losses are reduced with the sample-mean reducer by name, without a dedicated metric config. Moved the data and preprocessing configurations to ``resoterre.config.data``. (:issue:`187`, :pull:`209`).
* Read the CRCM emulator input and target normalization values from the most recent normalization statistics CSV files instead of hardcoded values (the old ``data_normalization_stats.csv`` is removed), choose the scenario and files with ``data.normalization_stats_scenario``, ``data.climate_vars_normalization_stats_file`` and ``data.forcings_normalization_stats_file``, and make the target normalization of each CRCM variable configurable with ``data.target_normalization`` (``min_max`` by default, ``celsius`` and ``z_score`` for ``tas``, ``mm_per_day`` for ``pr``; the latter three are incompatible with a positive ``ssim`` weight in ``loss.default`` or ``loss.variables``). (:issue:`205`, :issue:`206`, :pull:`208`).
* Add Slurm scripts for preprocessing and data analysis of the CRCM emulator. Document workflow in the repository README. (:issue:`180`, :pull:`203`).
* Add temporal quantile metrics (:issue:`195`, :pull:`190`).
* Refactor metric configurations to handle metric parameters and include plot specifications in the metrics config (:issue:`195`, :pull:`190`).
* Add learning rate scheduling (``training.lr_scheduler``, ``lr_warmup_epochs``, ``lr_min``: linear warm-up then cosine annealing) and early stopping (``training.early_stopping_patience``) to the CRCM emulator training, and shuffle the training data with a generator reseeded from ``training.seed`` and the epoch, so a resumed run shuffles like an uninterrupted one. The greenhouse gas inputs are now configurable with ``data.emission_names`` instead of hardcoded, and the U-Net linear input size follows from them. (:issue:`201`, :pull:`202`).
* Refactor CRCM emulator metric consolidation to use reducer strategies instead of if/else statements, and add an annualized spatial map and RMSE for days above a temperature threshold (default 30C). Configure ``metric.tas_day_threshold`` (Kelvin) and ``metric.days_per_year`` consistently across validation, inference and baseline evaluation using isolated metric instances. (:issue:`193`, :pull:`198`).
* Save the two-dimensional metrics of the CRCM emulator evaluations (e.g. ``bias_map``), which ``04_inference.py`` and ``02_score_baselines.py`` used to drop, as ``<prefix>_diagnostics.nc`` and as PNG figures for the metrics of ``plot.metric_mapping`` (``resoterre.pipelines.crcm_emulator.diagnostics_output``). (:issue:`191`, :pull:`192`).
* Add ``--save-predictions`` to the CRCM emulator ``04_inference.py`` to optionally save the U-Net predictions on the validation periods (and test periods with ``--test``) in the same zarr format as the baselines, one ``<experiment_name>_<gcm>_<scenario>_<member>.zarr`` per simulation in ``paths.output``. Predictions are not saved by default. (:issue:`189`, :pull:`188`).
* Report CRCM emulator metrics per scenario: ``data.training_periods``, ``validation_periods`` and ``test_periods`` are now dictionaries keyed by a label (e.g. ``historical``, ``future``), and results are keyed as ``<variable>/<metric>_<key>``. ``inference.test_metrics`` is renamed ``inference.evaluation_metrics`` and used for both validation and test; ``03_train.py``, ``04_inference.py`` and ``02_score_baselines.py`` evaluate on validation by default and on test with ``--test``, and non-single-valued metrics are not saved in the results JSON. Add ``training.seed`` for reproducibility. (:issue:`185`, :issue:`186`, :pull:`182`).
* Use ``cftime`` for every time axis in the CRCM emulator pipeline (including interpolation baseline generation & scoring). Zarr stores are opened with ``xarray.coders.CFDatetimeCoder(use_cftime=True)``, and source NetCDF files are decoded one file at a time by ``decode_time_axis`` so each file keeps its own time units. Shared dates across two datasets are found by ``get_intersection_slices``; windows filtered by start and end dates are found by ``get_period_slice``. Dates are matched by day. New stores record time as ``days since 1850-01-01`` in the calendar from ``gcm_calendars``, at midnight. ``standard``, ``gregorian`` and ``proleptic_gregorian`` are treated as the same calendar. Config dates are parsed as datetimes but converted to ``cftime.datetime`` in the calendar from ``gcm_calendars`` for date comparisons. Requires ``xarray >=2025.01.2``. (:issue:`149`, :pull:`175`).
* Add normalization statistics for forcings (linear vars) in the CRCM emulator data analysis and pool summary statistics across the scenarios of each member. (:issue:`172`, :pull:`179`).
* Normalize the greenhouse gas inputs (``CO2``, ``CH4``, ``N2O``, ``CFC12``, ``CFC11_eq``) of the CRCM emulator with the min and max of the ``forcing`` entries of the normalization statistics, clipped to [-1, 1], and embed them with a dense network before the U-Net bottleneck (``model.linear_embedding_sizes``). (:issue:`161`, :pull:`178`).
* Speed up the interpolation baseline: ``InterpolationBaseline.run`` writes contiguous runs of days instead of one day at a time, and ``InterpolationBaseline.evaluate`` scores it with parallel data loader workers; ``02_compute_baselines.py`` is renamed ``02_score_baselines.py``, which only scores the baseline (computed with the snakemake workflow) and saves the scores as JSON. Optionally log these scores to Comet ML during training (``training.log_interpolation_baseline``, e.g. ``tas/interpolation_baseline_validation_rmse``), scoring the baseline only if no saved scores are found, and evaluate the best checkpoint once on the test data at the end of ``03_train.py``. (:issue:`174`, :pull:`176`).
* Add bias map and mean bias metrics to the CRCM emulator validation (:issue:`102`, :pull:`171`)
* Add a ``metrics`` module for the CRCM emulator with configurable validation and test metrics selected by name (``training.validation_metrics``, ``inference.test_metrics``): ``max_value_absolute_error``, ``rmse``, ``ccc`` and ``wasserstein_distance``, computed on denormalized data, reported for each variable (e.g. ``tas/rmse``), with a per-metric aggregation (``reduction``), and refactor the trainer and ``04_inference.py`` to share one evaluation path. (:issue:`156`, :pull:`162`).
* Add interpolation baseline workflow (``03_baseline.smk``) for the CRCM emulator (:issue:`122`, :pull:`160`)
* Add a SLURM run script and a test-set evaluation script (``03_inference.py``) for the CRCM emulator, and improve the training pipeline with best and latest checkpoints, resuming training, Comet ML figures, ``tqdm`` progress bars and fewer GPU to CPU synchronizations. (:issue:`150`, :issue:`151`, :issue:`158`, :pull:`159`).
* Add normalization values based on the training dataset statistics. (:issue:`129`, :pull:`152`)
* Restructure all configuration classes as frozen ``pydantic`` models defined in the new ``resoterre.config`` package (``base``, ``ml``, ``downscaling``, ``crcm_emulator``), replacing ``dacite`` and the ``register_config`` registry; ``AdamConfig``/``AdamWConfig`` are merged into a single ``OptimizerConfig`` selected via ``optimizer_name``, and the ``type`` YAML key is no longer needed; ``CRCMEmulatorConfig`` is reorganized into nested groups (``paths``, ``preprocessing``, ``data``, ``model``, ``optimizer``, ``loss``, ``training``, ``inference``, ``debug``, ``analysis``, ``logger``) and its ``is_hyperparameter``/``is_setting`` field flags are dropped in favour of saving the full configuration (excluding ``logger``) under ``config`` in the training results JSON (dictionary-valued fields are logged to Comet ML as single JSON-string parameters); ``RDPSToHRDPSConfig`` is likewise nested (``paths``, ``preprocessing.hrdps``/``preprocessing.rdps``, ``data``, ``model``, ``loss``, ``training`` with ``training.optimizer``, ``inference``, ``diagnostics``, ``debug``); all configurations, including RDPS to HRDPS downscaling, now reject unknown YAML keys (descriptive keys such as ``workflow_command``, ``framework`` and grid extents move under a ``metadata`` block), and the ``runner_unet`` and ``ml_training_plot`` modules are removed. (:issue:`108`, :pull:`155`).
* Add option to fill NaN values with a windowed mean. (:issue:`130`, :pull:`134`).
* Add ``data_analysis`` package for the CRCM emulator: summary statistics, NaN cluster analysis, GCM versus coarsened RCM comparison, and range, mean, and sample plots. ``scripts/meta_workflows/crcm_emulator/01_data_analysis.py`` provides a workflow to run the data analysis from a CRCM emulator config (:issue:`91`, :pull:`133`).
* Refactor CRCM emulator preprocessing to produce a single zarr archive. (:issue:`132`), (:pull:`126`).
* Add ``CometMLLogger`` and ``ExperimentLoggerConfig`` classes to ``resoterre.pipelines.crcm_emulator.experiment_logger`` and integrate Comet ML experiment tracking (parameters, metrics, images/figures) into the CRCM emulator training pipeline. (:issue:`119`, :pull:`127`).
* Improve CWL metadata corresponding to deployable processes from resoterre source code version, authors and additional references (:pull:`148`).

Fixes
^^^^^
* Fix Zarr dataset caching in ``CRCMEmulatorDataset`` by avoiding redundant opens in ``__init__``, keeping cached handles open across ``__getitem__`` calls with LRU eviction, and excluding open handles when pickling for spawned ``DataLoader`` workers. (:pull:`246`).
* Fix hardcoded ``[-1, 1]`` color scale in ``balanced_ml_sample_figure`` by computing per-channel min max bounds and sharing target bounds across target and output subplots, as well as adding colorbars to target/output subplots. (:issue:`239`, :pull:`243`).
* Fix use of metrics mapping for metrics that cannot be computed per batch. (:pull:`215`).
* Fix Ruff PEP 695 checks by updating configuration generics and the recursive data loader type alias to Python 3.12 syntax. (:pull:`#212`)
* Fix transition from historical to ssp periods in GCM and CRCM preprocessing. (:issue:`153`, :pull:`134`).
* Fix ``vcs:tag`` reference in the notebook and corresponding STAC Item produced from it to refer to the actual Git tags for the repository.

.. _changes_0.1.3-dev.10:

`v0.1.3-dev.10 <https://github.com/Ouranosinc/resoterre/tree/v0.1.3-dev.10>`_ (2026-10-05)
------------------------------------------------------------------------------------------

Contributors: Blaise Gauvin St-Denis (:user:`bstdenis`), Trevor James Smith (:user:`Zeitsperre`), Nazim Azeli (:user:`Nazim-crim`), Francis Charette-Migneault (:user:`fmigneault`)

Changes
^^^^^^^
* Align notebook and STAC item generation with latest ``0.1.3-dev.10`` (:pull:`146`).
* Add STAC Item ``application``/``vcs`` metadata references (:pull:`146`).
* Update ``docker/Dockerfile.inference`` to package the regridding weight matrices and geophysical files (``orog.nc``, ``sftlf.nc``) into the inference image alongside the model. (:pull:`86`).
* Add ``examples/deploy/downscaling_generate_file_list.cwl`` Common Workflow Language process to list the RDPS files required for a given datetime range. (:pull:`86`).
* Add ``examples/deploy/downscaling_download_files.cwl`` Common Workflow Language process to download a list of files into a local directory. (:pull:`86`).
* Add ``examples/deploy/downscaling_unet_workflow.cwl`` Common Workflow Language workflow chaining the file list generation, file download, and UNet inference processes. (:pull:`86`).
* Drop support for Python 3.10. (:pull:`76`).
* Add support for Python 3.14. (:pull:`65`).
* Add ``data_info`` module. (:pull:`52`).
* Add ``data_io`` module. (:pull:`52`).
* Add ``forecast_utils`` module. (:pull:`52`).
* Add ``geo_utils`` module. (:pull:`52`).
* Add ``hrdps_integrity_check`` module. (:pull:`52`).
* Add ``hrdps_processing`` module. (:pull:`52`).
* Add ``rdps_integrity_check`` module. (:pull:`52`).
* Add ``rdps_processing`` module. (:pull:`52`).
* Add ``rdps_to_hrdps_inference`` module. (:pull:`52`).
* Add ``rdps_to_hrdps_training`` module. (:pull:`52`).
* Add ``nd_plots`` module. (:pull:`52`).
* Add ``calendar_utils`` module. (:pull:`52`).
* Add ``type_checker_utils`` module. (:pull:`52`).
* Add snakemake workflow for RDPS to HRDPS downscaling task. (:pull:`52`).
* Add ``netcdf_utils`` module. (:pull:`47`).
* Add ``timeseries`` module. (:pull:`47`).
* Add ``rdps_to_hrdps`` module. (:pull:`47`).
* Add ``DatasetWithSplits``, ``DatasetWithSave`` and ``DatasetFromNetCDFSave`` classes to ``data_loader_utils`` module. (:pull:`47`).
* Add ``dataset_manager`` module. (:pull:`47`).
* Add ``ml_loops`` module. (:pull:`47`).
* Add ``NeuralNetworksManager`` class to ``network_manager`` module. (:pull:`47`).
* Add ``LinearReLU`` class to ``neural_networks_basic`` module. (:pull:`47`).
* Add ``ml_sample_plot`` module. (:pull:`47`).
* Add ``ml_training_plot`` module. (:pull:`47`).
* Add ``logging_utils`` module. (:pull:`47`).
* Add ``memory_utils`` module. (:pull:`47`).
* Add ``utils`` module. (:pull:`47`).
* Add ``override_config_paths`` function to ``io_utils.py`` to allow overriding config values at runtime. (:pull:`47`).
* Update ``downscaling_inference_rdps_to_hrdps.py`` CLI to support the following arguments for overriding config values. (:pull:`47`).
    * ``--preprocess_batch``: Path to the preprocessed batch file (overrides ``path_preprocessed_batch`` in config).
    * ``--path_models``: Path to the directory containing the pre-trained model (overrides ``path_models`` in config).
    * ``--path_output``: Path to the directory where inference results will be saved (overrides ``path_output`` in config).
* Add ``examples/deploy`` folder with example files for model deployment using Common Workflow Language and Weaver. (:pull:`47`).
    * Add ``unet.cwl`` Common Workflow Language file for model inference.
    * Add ``execute_unet_cwl_schema.yml`` for deployment using weaver.
* Add ``docker`` folder with Dockerfile for resoterre and model inference. (:pull:`47`).
    * Add ``Dockerfile.base`` for resoterre package
    * Add ``Dockerfile.inference`` for model inference using preprocess data.
* Add ``model/`` entry to ``.gitignore`` to avoid model checkpoint inclusion from ``docker/README.md`` procedure.
* Add notebooks/unetToMLM.ipynb to describe the UNet downscaling model by generating a STAC Item and Collection validated with the STAC MLM and Datacube extensions. (:pull:`21`).
* Add UNet option to go to a linear layer at the bottom for 1D inputs. (:pull:`23`).
* Add UNet option to use inputs in the last layer for static features. (:pull:`23`).
* Add ``config_utils`` module. (:pull:`23`).
* Add ``variables`` module. (:pull:`23`).
* Add ``hrdps_variables`` module. (:pull:`23`).
* Add ``rdps_variables`` module. (:pull:`23`).
* Add ``rdps_to_hrdps_workflow`` module. (:pull:`23`).
* Add ``io_utils`` module. (:pull:`23`).
* Add ``runner_unet`` module. (:pull:`23`).
* Add ``snakemake_utils`` module. (:pull:`23`).

Fixes
^^^^^
* Fix STAC collection ``extent`` misaligned against generated Item (:pull:`146`).
* Fix typing issues with data_loader_kwargs. (:pull:`64`).
* Fix broken types-PyYAML dependency in environment-dev.yml. (:pull:`64`).
* Set GitHub workflows to support Python version 3.13. (:pull:`22`).
* Set GitHub workflows to support Python version 3.14. (:pull:`65`).

Internal changes
^^^^^^^^^^^^^^^^
* Updated the cookiecutter template. (:pull:`24`):
    * Replaced ``tox.ini`` with new ``tox.toml`` spec
    * Enabled the labelling workflow
    * Updated ``pyproject.toml`` to use PEP 639
    * Added a ``CITATION.cff`` file
    * Replaced the `python-coveralls` dependency (abandoned) for the `coverallsapp/github-action`
    * Updated the ``CODE_OF_CONDUCT.md`` to Contributor Covenant v3.0
* Updated the cookiecutter template. (:pull:`65`):
    * Updated GitHub Workflows to use more secure actions/connections
    * Replaced `pre-commit` with `prek`. Updates pre-commit hooks
    * GenAI contributions guidelines have been added to project files
    * `dependency-groups` are now used for managing development/testing/documentation dependencies (PEP 735)
    * General development/documentation dependency updates.
    * Makefile recipes now handle some dependency management commands
    * `tox.toml` now uses `dependency-groups` and Makefile
    * `pytest` has been updated to v9.0. Now uses TOML-based configuration spec
    * Linting tools now include `vulture`, `deptry`, `yamllint`, and `codespell`
* Updated the cookiecutter template. (:pull:`76`):
    * Restrict token permissions in some overly-permissive workflows.
    * Replace the PyPI source for `types-pyyaml` with the conda package equibalent in `environment.yml`.
    * Update documentation and AI-related guides based on internal discussions.

.. _changes_0.1.2:

`v0.1.2 <https://github.com/Ouranosinc/resoterre/tree/v0.1.2>`_ (2025-08-14)
----------------------------------------------------------------------------

Contributors: Blaise Gauvin St-Denis (:user:`bstdenis`)

Changes
^^^^^^^
* Add ``DenseUNet`` class to ``neural_networks_unet`` module. (:pull:`11`)
* Add ``DenseUNetConfig`` class to ``neural_networks_unet`` module. (:pull:`11`)
* Refactor handling of initialization functions in neural network modules. (:pull:`11`)
* Add ``data_loader_utils`` module. (:pull:`11`)

.. _changes_0.1.1:

`v0.1.1 <https://github.com/Ouranosinc/resoterre/tree/v0.1.1>`_ (2025-07-29)
----------------------------------------------------------------------------

Contributors: Blaise Gauvin St-Denis (:user:`bstdenis`), Trevor James Smith (:user:`Zeitsperre`).

Changes
^^^^^^^
* Add ``network_manager`` module. (:pull:`8`).
    * ``nb_of_parameters`` function to count the number of parameters in a network.
* Add ``neural_networks_basic`` module. (:pull:`8`).
    * ``ModuleWithInitTracker`` and ``ModuleInitFnTracker`` classes to track module initialization functions.
    * ``SEBlock`` class for Squeeze-and-Excitation blocks.
* Add ``neural_networks_unet`` module. (:pull:`8`).
    * ``UNet`` class for U-Net architecture.
* First release of `resoterre` on PyPI.
