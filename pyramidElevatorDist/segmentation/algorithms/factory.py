"""Registry of the segmentation algorithms.

An algorithm joins the registry by decorating its class::

    @SegmentationAlgorithmFactory.register(SegmentAlgorithm.ACC_TEMPLATE_MATCH)
    class TemplateMatchSegmenter(SegmentationAlgorithm): ...

and is built by name, or from a run config::

    segmentor = SegmentationAlgorithmFactory.create("acc_template_match")
    segmentor = SegmentationAlgorithmFactory.from_config(
        SEGMENT_ALGORITHM_CONFIG(algorithm=SegmentAlgorithm.ACC_TEMPLATE_MATCH))
    rides = segmentor.findSegmentsInData({"accelerometer": acc})

Names are the :class:`~.configTypes.SegmentAlgorithm` values, so adding an
algorithm means: a new enum value, a new module with the decorated class, a
``hyperparameters.yaml`` next to it, and an import in
``segmentation/algorithms/__init__.py`` (which is what runs the decorator).
"""

from __future__ import annotations

from typing import Any, Callable

from pyramidElevatorDist.exceptions import UnknownAlgorithmError

from .base import SegmentationAlgorithm
from .configTypes import SEGMENT_ALGORITHM_CONFIG, SegmentAlgorithm

__all__ = ["SegmentationAlgorithmFactory"]


class SegmentationAlgorithmFactory:
    """Maps algorithm names to :class:`SegmentationAlgorithm` subclasses."""

    _registry: dict[str, type[SegmentationAlgorithm]] = {}

    @classmethod
    def register(cls, name: SegmentAlgorithm | str) -> Callable[
            [type[SegmentationAlgorithm]], type[SegmentationAlgorithm]]:
        """Class decorator: register the class under ``name``."""
        key = SegmentAlgorithm(name).value

        def decorator(algo_cls: type[SegmentationAlgorithm]
                      ) -> type[SegmentationAlgorithm]:
            if not issubclass(algo_cls, SegmentationAlgorithm):
                raise TypeError(
                    f"{algo_cls.__name__} must subclass SegmentationAlgorithm"
                )
            if key in cls._registry and cls._registry[key] is not algo_cls:
                raise ValueError(
                    f"segmentation algorithm {key!r} is already registered "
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
    def get(cls, name: SegmentAlgorithm | str) -> type[SegmentationAlgorithm]:
        """The class registered under ``name``."""
        key = name.value if isinstance(name, SegmentAlgorithm) else name
        try:
            return cls._registry[key]
        except (KeyError, TypeError):
            raise UnknownAlgorithmError(
                f"unknown segmentation algorithm {name!r}; choose one of "
                f"{cls.names()!r}."
            ) from None

    @classmethod
    def create(cls, name: SegmentAlgorithm | str,
               **kwargs: Any) -> SegmentationAlgorithm:
        """Instantiate the algorithm registered under ``name``.

        ``kwargs`` go to the constructor (``config`` or ``overrides``).
        """
        return cls.get(name)(**kwargs)

    @classmethod
    def from_config(cls, config: SEGMENT_ALGORITHM_CONFIG) -> SegmentationAlgorithm:
        """Instantiate the algorithm a run config selects: its
        ``hyperparameters.yaml`` with ``config.overrides`` applied."""
        return cls.create(config.algorithm, overrides=config.overrides)
