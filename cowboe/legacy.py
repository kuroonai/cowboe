"""
The function names used before version 1.2.

Each one is a thin wrapper around the class that now does the work, so
scripts written for earlier versions keep running unchanged. New code can use
either these or the classes directly.
"""

from .comparison import ComparisonAnalyzer
from .neldermead import NelderMead, NMProgressAnalyzer, SurfacePlotter, create_progress_file
from .plotting import PMFPlotter
from .trajectory import KSAnalyzer, OverlapAnalyzer, TrajectoryProcessor
from .windows import pmf_to_points

__all__ = ['pmftopoints', 'cowboefit', 'cowboeNM', 'cowboeRNM', 'progressfile', 'NMprogress',
           'cowboe3Dsurface', 'pmfcompare', 'pmfdiff', 'cowboe_pmfplot', 'cowboeKS', 'cowboe_OVL',
           'cowboe_trajcut']


def pmftopoints(**kwargs):
    """
    Takes the test pmf file as input and generates gradient and initial guess
    for windows. Same as :func:`~cowboe.pmf_to_points`.

    Parameters:
        location : string
            Folder holding the test pmf file; the pickled variable file is saved here.

        testpmf : string
            Name of the test pmf file.

        order : int
            Order for polynomial fit.

    Returns:
        None
    """
    pmf_to_points(**kwargs)
    return None


def cowboefit(**kwargs):
    """
    Finds the fitness of a test pmf curve against the benchmark.
    Same as :meth:`ComparisonAnalyzer.calculate_pmf_difference`.

    Parameters:
        test : str
            Name of the pmf curve being tested.

        bench : str
            Name of the benchmark pmf curve.

        frommin : bool
            Whether to consider the error only after the minimum positions,
            i.e. from x where pmf=0. Default True.

    Returns:
        outdict : dict
            Dictionary with all the calculated deviation information.
    """
    return ComparisonAnalyzer().calculate_pmf_difference(
        kwargs['test'], kwargs['bench'], from_min=kwargs.get('frommin', True))


def cowboeNM(**kwargs):
    """
    Nelder-Mead optimization algorithm for the cowboe module.
    Same as :meth:`NelderMead.optimize`.

    Parameters:
        A : array
            A values of the 3 initial points for the 2 parameter optimization.

        V : array
            V or energy barrier values of the 3 initial points.

        fit : array
            Fitness of the 3 points against the benchmark.

    Returns:
        conv : dict
            Dictionary with possible moves for the current simplex.
    """
    return NelderMead().optimize(kwargs['A'], kwargs['V'], kwargs['fit'], restricted=False)


def cowboeRNM(**kwargs):
    """
    (Restricted) Nelder-Mead optimization algorithm for the cowboe module.
    Same as cowboeNM but without the expansion move.

    Parameters:
        A : array
            A values of the 3 initial points for the 2 parameter optimization.

        V : array
            V or energy barrier values of the 3 initial points.

        fit : array
            Fitness of the 3 points against the benchmark.

    Returns:
        conv : dict
            Dictionary with possible moves for the current simplex.
    """
    return NelderMead().optimize(kwargs['A'], kwargs['V'], kwargs['fit'], restricted=True)


def progressfile(**kwargs):
    """
    Creates the progress file from an n*3*3 array. Gives the progress.txt file.
    Same as :func:`~cowboe.create_progress_file`.

    Parameters:
        points : numpy array in the shape of n*3*3
            An array of all the simplexes obtained.

    Returns:
        None
    """
    create_progress_file(kwargs['points'])
    return None


def NMprogress(**kwargs):
    """
    Summarizes the progress of the algorithm: a figure per step, a gif, and
    the area and stopping criterion of the simplexes.
    Same as :meth:`NMProgressAnalyzer.analyze_progress`.

    Parameters:
        progressfile : str
            Name of the progress file: A, V and fit() in 3 columns, in groups
            of 3 rows (the three vertices of the simplex at any given step).

    Returns:
        None
    """
    NMProgressAnalyzer().analyze_progress(kwargs['progressfile'])
    return None


def cowboe3Dsurface(**kwargs):
    """
    Constructs a 3D surface plot of the evaluated parameter combinations and
    saves it in mp4 format. Needs ffmpeg installed in the path.
    Same as :meth:`SurfacePlotter.create_surface_plot`.

    Parameters:
        progressfile : str
            Name of the progress file.

        fps : int, optional
            Frames per second for the animation. Default value is 15.

        dpi : int, optional
            Dots per inch value for the animation. Default value is 300.

        name : str, optional
            File name for the animation. Default value is 'cowboe3Dsurface.mp4'.

    Returns:
        None
    """
    SurfacePlotter().create_surface_plot(kwargs['progressfile'], fps=kwargs.get('fps', 15),
                                         dpi=kwargs.get('dpi', 300),
                                         name=kwargs.get('name', 'cowboe3Dsurface.mp4'))
    return None


def pmfcompare(**kwargs):
    """
    Plots several pmf curves together. Same as :meth:`ComparisonAnalyzer.compare_pmfs`.

    Parameters:
        pmfs : list or tuple
            Names of the PMF files to be plotted.

        name : str
            Name to save the output with.

        splices : list
            For each pmf curve, the number of leading rows to skip.

        markzero : bool
            Whether to mark y = 0 with a dashed line or not.

        markers, colors, linestyles : list
            matplotlib styles to use for each curve.

        mfc : str
            Marker face color.

        lloc : str
            Legend location 'inside' or 'outside'.

    Returns:
        None
    """
    ComparisonAnalyzer().compare_pmfs(
        kwargs['pmfs'], kwargs['name'], kwargs['splices'], markzero=kwargs.get('markzero', False),
        markers=kwargs.get('markers'), colors=kwargs.get('colors'), linestyles=kwargs.get('linestyles'),
        mfc=kwargs.get('mfc', 'none'), lloc=kwargs.get('lloc', 'outside'))
    return None


def pmfdiff(**kwargs):
    """
    Plots two pmf curves and the abs difference between them. Only the reaction
    coordinate values present in both files are used.
    Same as :meth:`ComparisonAnalyzer.plot_difference`.

    Parameters:
        pmf1 : str
            Name of the curve 1 (PMF) file.

        pmf2 : str
            Name of the curve 2 (PMF) file.

        name : str
            Name to save the output with.

    Returns:
        None
    """
    ComparisonAnalyzer().plot_difference(kwargs['pmf1'], kwargs['pmf2'], kwargs['name'])
    return None


def cowboe_pmfplot(**kwargs):
    """
    Plots the pmf curve of a given free energy file. Same as :meth:`PMFPlotter.plot_pmf`.

    Parameters:
        pmf : str
            Name of the PMF file.

        name : str
            Name to save the output with.

        splice : int, optional
            Number of leading rows to skip. Default 0.

    Returns:
        None
    """
    PMFPlotter().plot_pmf(kwargs['pmf'], kwargs['name'], splice=kwargs.get('splice', 0))
    return None


def cowboeKS(**kwargs):
    """
    Computes the Kolmogorov-Smirnov statistic between each window's full
    trajectory and a percentage of it. Same as :meth:`KSAnalyzer.analyze_distributions`.

    Parameters:
        location : str
            Location of all the trajectory files for a given point.

        listfile : str
            Name of the file listing the trajectory files in the ascending order of windows.

        percentage : float or str
            Percentage of the total sampling to perform the test on, e.g. 80.

    Returns:
        None
    """
    KSAnalyzer().analyze_distributions(kwargs['location'], kwargs['listfile'], kwargs['percentage'])
    return None


def cowboe_OVL(**kwargs):
    """
    Calculates the coefficient of overlap (OVL) for different window's
    distribution. Same as :meth:`OverlapAnalyzer.calculate_overlap`.

    Parameters:
        location : str
            Location of all the trajectory files for a given point.

        listfile : str
            Name of the file listing the trajectory files in the ascending order of windows.

        name : str
            Name for the Overlap calculation (generally name of the point).

        distplot : bool, optional
            Switches the distribution plot with overlap on or off. Default off.

    Returns:
        None
    """
    OverlapAnalyzer().calculate_overlap(kwargs['location'], kwargs['name'], kwargs['listfile'],
                                        distplot=kwargs.get('distplot', False))
    return None


def cowboe_trajcut(**kwargs):
    """
    Slices the trajectories and creates new trajectory files with given
    percentage of the total sampling. Same as :meth:`TrajectoryProcessor.slice_trajectories`.

    Parameters:
        start : int
            Index of the starting point; 0 starts from the beginning.

        percentage : float
            Percentage of the sampling (points) to use from total sampling.

        location : str
            Location of all the trajectory files for a given point.

        listfile : str, optional
            Name of the metadata file to copy alongside.

        name : str
            Name of the point.

    Returns:
        None
    """
    TrajectoryProcessor.slice_trajectories(kwargs['location'], kwargs['name'], kwargs['percentage'],
                                           start=kwargs['start'], listfile=kwargs.get('listfile'))
    return None
