"""Utilities for handling configuration classes."""

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from resoterre.io_utils import get_yaml_dict


def apply_config_overrides(config_dict: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """
    Apply ``dotted.key=value`` overrides to a configuration dictionary.

    Parameters
    ----------
    config_dict : dict[str, Any]
        Base configuration dictionary. Not modified in place.
    overrides : Sequence[str]
        Override expressions of the form ``key.subkey=value``. Values are parsed with ``yaml.safe_load``, so
        numbers, booleans, ``null``, lists, and mappings work as in YAML.

    Returns
    -------
    dict[str, Any]
        A deep copy of ``config_dict`` with all overrides applied.

    Raises
    ------
    ValueError
        If an override string is malformed, has an invalid YAML value, or attempts to traverse a non-mapping value.
    """
    updated = copy.deepcopy(config_dict)
    for override in overrides:
        key_path, sep, raw_value = override.partition("=")
        key_path = key_path.strip()
        if not sep or not key_path:
            raise ValueError(f"Invalid override {override!r}: expected 'key.path=value'.")
        keys = key_path.split(".")
        if any(not key or key != key.strip() for key in keys):
            raise ValueError(f"Invalid override key path {key_path!r} in {override!r}.")
        try:
            parsed_value = yaml.safe_load(raw_value)
        except yaml.YAMLError as err:
            raise ValueError(f"Invalid override value in {override!r}: {err}") from err

        current: dict[str, Any] = updated
        for idx, segment in enumerate(keys[:-1]):
            if segment not in current or current[segment] is None:
                current[segment] = {}
            elif not isinstance(current[segment], dict):
                parent_path = ".".join(keys[: idx + 1])
                raise ValueError(f"Cannot override {key_path!r}: {parent_path!r} is not a mapping.")
            current = current[segment]
        current[keys[-1]] = parsed_value
    return updated


def config_from_yaml[T: BaseModel](
    config_cls: type[T],
    yaml_obj: dict[str, Any] | Path | str,
    remove_keys: list[str] | None = None,
    overrides: Sequence[str] | None = None,
) -> T:
    """
    Create a configuration object from a YAML object.

    Parameters
    ----------
    config_cls : type[T]
        The pydantic configuration class to instantiate.
    yaml_obj : dict | Path | str
        The YAML object to convert.
    remove_keys : list[str], optional
        Keys to remove from the YAML object before creating the configuration object.
    overrides : Sequence[str], optional
        Override expressions of the form ``key.subkey=value`` applied before validation.

    Returns
    -------
    T
        An instance of the configuration class populated from the YAML object.
    """
    yaml_data = dict(get_yaml_dict(yaml_obj))
    if remove_keys is not None:
        for key in remove_keys:
            yaml_data.pop(key, None)
    if overrides:
        yaml_data = apply_config_overrides(yaml_data, overrides)
    config: T = config_cls.model_validate(yaml_data)
    return config
