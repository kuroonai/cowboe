"""
COWBOE - Construction Of Windows Based On free Energy.

Package for optimization and selection of parameters for umbrella sampling.

The work is done by a set of classes (:class:`WindowCalculator`,
:class:`ComparisonAnalyzer`, :class:`NelderMead`, ...). The function names
used before version 1.2 (``pmftopoints``, ``cowboefit``, ``cowboeNM``, ...)
remain available and call the same classes.
"""

from .version import __version__

from .settings import SETTINGS, update_settings, settings_update, cowboe_settings, wham_settings
from ._utils import FileHandler
from .plotting import Visualizer, PMFPlotter
from .windows import pmf_to_points, WindowCalculator, cowboe
from .wham import cowboe_wham
from .comparison import ComparisonAnalyzer
from .neldermead import (GeneralizedNelderMead, NelderMead, NMProgressAnalyzer, SurfacePlotter,
                         create_progress_file)
from .trajectory import KSAnalyzer, OverlapAnalyzer, TrajectoryProcessor
from .legacy import (pmftopoints, cowboefit, cowboeNM, cowboeRNM, progressfile, NMprogress,
                     cowboe3Dsurface, pmfcompare, pmfdiff, cowboe_pmfplot, cowboeKS, cowboe_OVL,
                     cowboe_trajcut)

__all__ = [
    # functions
    'pmf_to_points', 'cowboe', 'cowboe_wham', 'create_progress_file',
    # classes
    'WindowCalculator', 'ComparisonAnalyzer', 'PMFPlotter', 'Visualizer', 'FileHandler',
    'NelderMead', 'GeneralizedNelderMead', 'NMProgressAnalyzer', 'SurfacePlotter',
    'KSAnalyzer', 'OverlapAnalyzer', 'TrajectoryProcessor',
    # settings
    'SETTINGS', 'update_settings', 'settings_update', 'cowboe_settings', 'wham_settings',
    # names used before version 1.2
    'pmftopoints', 'cowboefit', 'cowboeNM', 'cowboeRNM', 'progressfile', 'NMprogress',
    'cowboe3Dsurface', 'pmfcompare', 'pmfdiff', 'cowboe_pmfplot', 'cowboeKS', 'cowboe_OVL',
    'cowboe_trajcut',
]
