"""Registry of the prediction algorithms.

An algorithm joins the registry by decorating its class::

    @PredictionAlgorithmFactory.register(PredictAlgorithm.ZUPT_ACCEL)
    class ZuptAccelEstimator(PredictionAlgorithm): ...

and is built by name, or from a run config::

    predictor = PredictionAlgorithmFactory.create("zupt_accel")
    predictor = PredictionAlgorithmFactory.from_config(
        PREDICT_ALGORITHM_CONFIG(algorithm=PredictAlgorithm.ZUPT_ACCEL))
    out = predictor.predictSegment(PredictionInput(...))      # whole session
    out = predictor.predictWindow(ride, pre=pre, post=post)   # pre-cut window

Names are the :class:`~.configTypes.PredictAlgorithm` values, so adding an
algorithm means: a new enum value, a new module with the decorated class, a
``hyperparameters.yaml`` next to it, and an import in
``prediction/algorithms/__init__.py`` (which is what runs the decorator).
"""

from __future__ import annotations

from typing import Any, Callable

from pyramidElevatorDist.exceptions import UnknownAlgorithmError

from .base import PredictionAlgorithm
from .configTypes import PREDICT_ALGORITHM_CONFIG, PredictAlgorithm

__all__ = ["PredictionAlgorithmFactory"]


class PredictionAlgorithmFactory:
    """Maps algorithm names to :class:`PredictionAlgorithm` subclasses."""

    _registry: dict[str, type[PredictionAlgorithm]] = {}

    @classmethod
    def register(cls, name: PredictAlgorithm | str) -> Callable[
            [type[PredictionAlgorithm]], type[PredictionAlgorithm]]:
        """Class decorator: register the class under ``name``."""
        key = PredictAlgorithm(name).value

        def decorator(algo_cls: type[PredictionAlgorithm]
                      ) -> type[PredictionAlgorithm]:
            if not issubclass(algo_cls, PredictionAlgorithm):
                raise TypeError(
                    f"{algo_cls.__name__} must subclass PredictionAlgorithm"
                )
            if key in cls._registry and cls._registry[key] is not algo_cls:
                raise ValueError(
                    f"prediction algorithm {key!r} is already registered "
                    f"({cls._registry[key].__name__})"
                )
            algo_cls.name = key
            cls._registry[key] = algo_cls
            return algo_cls

        return decorator

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """Registered names, in registration order."""
        return tuple(cls._registry)

    @classmethod
    def get(cls, name: PredictAlgorithm | str) -> type[PredictionAlgorithm]:
        """The class registered under ``name``."""
        key = name.value if isinstance(name, PredictAlgorithm) else name
        try:
            return cls._registry[key]
        except (KeyError, TypeError):
            raise UnknownAlgorithmError(
                f"unknown prediction algorithm {name!r}; choose one of "
                f"{cls.names()!r}."
            ) from None

    @classmethod
    def create(cls, name: PredictAlgorithm | str,
               **kwargs: Any) -> PredictionAlgorithm:
        """Instantiate the algorithm registered under ``name``.

        ``kwargs`` go to the constructor (``config`` or ``overrides``).
        """
        return cls.get(name)(**kwargs)

    @classmethod
    def from_config(cls, config: PREDICT_ALGORITHM_CONFIG) -> PredictionAlgorithm:
        """Instantiate the algorithm a run config selects: its
        ``hyperparameters.yaml`` with ``config.overrides`` applied."""
        return cls.create(config.algorithm, overrides=config.overrides)
