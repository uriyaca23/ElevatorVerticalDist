# The active detector lives in ``check_grid_across_signal.detect``; it is
# registered as a segmentation algorithm by ``segmenter.TemplateMatchSegmenter``.
from .segmenter import TemplateMatchSegmenter

__all__ = ["TemplateMatchSegmenter"]
