"""Read the YAML hyperparameter files that ship next to the code.

Every algorithm keeps its live hyperparameters in a ``hyperparameters.yaml``
beside its implementation; the matching pydantic model (no defaults) is the
schema the file is validated against, so the YAML is the single source of
the values.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from pyramidElevatorDist.exceptions import ConfigurationError

__all__ = ["read_hyperparameters", "load_hyperparameters"]

M = TypeVar("M", bound=BaseModel)


def read_hyperparameters(path: Path | str) -> dict[str, Any]:
    """The raw mapping stored in ``path``."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(
            f"cannot read the hyperparameter file {path} "
            f"({type(exc).__name__}: {exc}). It ships with the package - "
            f"re-install it or restore the file."
        ) from exc
    if not isinstance(data, dict):
        raise ConfigurationError(
            f"the hyperparameter file {path} must hold a mapping of "
            f"name: value, got {type(data).__name__}."
        )
    return dict(data)


def load_hyperparameters(path: Path | str, model: type[M],
                         overrides: Mapping[str, Any] | None = None) -> M:
    """Validate the file's values (plus ``overrides``) against ``model``."""
    params = read_hyperparameters(path)
    params.update(overrides or {})
    try:
        return model(**params)
    except ValidationError as exc:
        raise ConfigurationError(
            f"invalid {model.__name__} hyperparameters from {path}"
            f"{' with overrides ' + repr(dict(overrides)) if overrides else ''}:"
            f" {exc}"
        ) from exc
