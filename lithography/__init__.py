"""Computational lithography: partially coherent imaging, resist, metrology, OPC and ILT.

Repository: https://github.com/CommonCapital/Computational-Lithography-Simulator
Builds on the Optical Diffraction Simulator: https://github.com/CommonCapital/Optical-Diffraction-Simulator

Public API::

    from lithography import Optics, SourceShape, sample_source, Imager, ResistModel
    from lithography import patterns, metrics, process_window, opc, ilt
"""

from . import analytic, geometry, ilt, metrics, opc, patterns, process_window
from .imaging import Imager, coherent_image
from .pupil import Optics
from .resist import ResistModel
from .source import SourcePoints, SourceShape
from .source import sample as sample_source

__version__ = "1.0.0"
__all__ = [
    "Imager",
    "Optics",
    "ResistModel",
    "SourcePoints",
    "SourceShape",
    "analytic",
    "coherent_image",
    "geometry",
    "ilt",
    "metrics",
    "opc",
    "patterns",
    "process_window",
    "sample_source",
]
