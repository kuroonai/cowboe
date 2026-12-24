"""
Window construction: from a test PMF to umbrella sampling windows, force
constants and sampling times.

:func:`pmf_to_points` turns the test PMF into the gradient the algorithm works
on, :class:`WindowCalculator` holds the numerical method, and :func:`cowboe`
runs it for one parameter combination and writes the results and figures.
"""

import math
import os
import warnings

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.interpolate import interp1d
from scipy.signal import argrelextrema

from ._utils import FileHandler, legacy_arguments, require
from .plotting import Visualizer
from .settings import SETTINGS

__all__ = ['pmf_to_points', 'WindowCalculator', 'cowboe']


def pmf_to_points(location=None, test_pmf=None, order=None, **legacy):
    """
    Takes the test pmf file as input and generates the gradient and the
    initial guess for the windows.

    The test PMF is smoothed with a polynomial fit, differentiated, and the
    absolute gradient is interpolated onto a fine grid. The result is saved as
    ``variables.pkl`` in ``location`` for :func:`cowboe`.

    Args:
        location (str): Folder holding the test pmf file. The pickled variable
            file and the figures are written here too.
        test_pmf (str): Name of the test pmf file.
        order (int, optional): Order of the polynomial fit. Default is the
            'polynomial_fit_order' setting.

    Returns:
        dict: ``x`` and ``y`` (reaction coordinate and absolute gradient on the
        fine grid, from the far end of the coordinate inwards), ``extremes``,
        ``crest`` and ``trough`` (indices of the extreme points of the
        gradient) and ``variables_file`` (path of the pickle).
    """
    args = legacy_arguments('pmf_to_points', legacy, {'testpmf': 'test_pmf'},
                            {'test_pmf': test_pmf})
    test_pmf = args['test_pmf']
    require('pmf_to_points', location=location, test_pmf=test_pmf)

    settings = SETTINGS["common"]
    viz = Visualizer(settings)
    loc = os.path.abspath(location)
    order = settings["polynomial_fit_order"] if order is None else order

    data = np.loadtxt(os.path.join(loc, test_pmf))
    coordinate, free_energy = data[:, 0], data[:, 1]

    # leading inf entries (unsampled bins) are dropped
    finite = np.flatnonzero(~np.isinf(free_energy))
    first = finite[0] if len(finite) else 0
    free_energy = free_energy[first:]
    coordinate = coordinate[first:]

    # The conventional window settings default to the system the method was
    # developed on; warn when they clearly do not describe this PMF.
    rc_first, rc_last = settings["conv_min_first_window"], settings["conv_min_last_window"]
    tolerance = 2.0 * settings["conventional_window_width"]
    if abs(coordinate.min() - rc_first) > tolerance or abs(coordinate.max() - rc_last) > tolerance:
        warnings.warn("The test PMF spans {:.3f} to {:.3f} along the reaction coordinate, but the settings "
                      "describe a conventional scheme from {} to {} ('conv_min_first_window', "
                      "'conv_min_last_window'; before 1.2: 'conv. min of 1st window', 'conv. min of last window'). "
                      "Update these, 'conventional_window_width' and 'conventional_window_count' with "
                      "update_settings('common', {{...}}) before calling cowboe()."
                      .format(coordinate.min(), coordinate.max(), rc_first, rc_last), stacklevel=2)

    # polynomial fitting
    smoothed = np.poly1d(np.polyfit(coordinate, free_energy, order))(coordinate)
    viz.plot_pmf_and_fit(coordinate, free_energy, smoothed,
                         os.path.join(loc, viz.filename('PMF-actual+polyfit')))

    # gradient of the actual and of the smoothed pmf
    spacing = coordinate[1] - coordinate[0]
    gradient = np.abs(np.gradient(free_energy, spacing))
    gradient_file = os.path.join(loc, 'pol_smooth-grad.txt')
    np.savetxt(gradient_file, np.c_[coordinate, np.gradient(smoothed, spacing)], fmt='%.4f')
    # The algorithm works on the values as saved, i.e. rounded to 4 decimals.
    saved = np.loadtxt(gradient_file)
    position, smooth_gradient = saved[:, 0], np.abs(saved[:, 1])
    viz.plot_gradient(position, gradient, smooth_gradient,
                      os.path.join(loc, viz.filename('gradient-actual+polyfit')))

    # Flipping the reaction coordinate and interpolating onto a fine grid
    x, y = np.flip(position), np.flip(smooth_gradient)
    interpolate = interp1d(x, y, kind='cubic')
    x = np.linspace(x[0], x[-1], settings["datapoints"])
    y = interpolate(x)

    # crests and troughs of the smoothed gradient
    crest = argrelextrema(y, np.greater_equal, order=1)[0]
    trough = argrelextrema(y, np.less_equal, order=1)[0]
    extremes = np.sort(np.concatenate((crest, trough)))
    extreme_values = y[extremes].astype(float)

    viz.plot_window_guess(x, y, extremes, crest, trough, os.path.join(loc, viz.filename('guess')))

    # window bounds of the initial guess
    bounds = tuple(tuple(np.arange(extremes[i], extremes[i + 1] + 1)) for i in range(len(extremes) - 1))

    variables_file = os.path.join(loc, 'variables.pkl')
    FileHandler.save_pickle(variables_file, [x, y, extremes, extreme_values, crest, trough, bounds])

    return {'x': x, 'y': y, 'extremes': extremes, 'crest': crest, 'trough': trough,
            'variables_file': variables_file}


class WindowCalculator:
    """
    The cowboe window construction method, free of file output and figures.

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.

    Example::

        points = pmf_to_points(location='.', test_pmf='test_pmf.txt')
        result = WindowCalculator().build(points['x'], points['y'], points['extremes'],
                                          param_a=3.5, param_v=0.8, sampling_considered=8)
        result['count'], result['force_constants']
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]

    @staticmethod
    def calculate_width(max_gradient, param_a, param_b):
        """
        Window width for the largest gradient inside the window::

            w = 1 / (max_gradient / A + 1 / B)
        """
        return round(1 / ((max_gradient / param_a) + (1 / param_b)), 6)

    @staticmethod
    def _neighbours(array, value):
        """Indices of the entries of a sorted ``array`` just below and just above ``value``."""
        difference = np.array([entry - value for entry in array])
        below = list(difference).index(max(difference[difference <= 0]))
        above = list(difference).index(min(difference[difference >= 0]))
        if array[0] < array[-1]:
            return below, above
        return above, below

    def find_windows(self, x, y, extremes, param_a, param_b, log=None):
        """
        Find the window boundaries.

        Starting from ``x[0]`` (the far end of the reaction coordinate) each
        boundary is placed so that the window width equals
        :meth:`calculate_width` of the largest gradient inside that window.
        The width depends on the boundary and the boundary on the width, so
        each one is located by bisection between extreme points of the gradient.

        Args:
            x, y (array): Reaction coordinate (descending) and absolute gradient
                on the fine grid, from :func:`pmf_to_points`.
            extremes (array): Indices of the extreme points of ``y``.
            param_a, param_b (float): Parameters A and B of the width equation.
            log (callable, optional): Receives the step-by-step messages
                (called like ``print``).

        Returns:
            tuple: ``(windows, indices)``: the boundary positions in descending
            order and the grid index of each boundary in the order found.
        """
        if log is None:
            def log(*args, **kwargs):
                pass

        def ww(max_gradient):
            return self.calculate_width(max_gradient, param_a, param_b)

        narrow = self._neighbours

        R = 0
        windows = [x[R]]
        Rs = [R]

        whilec = -1
        while R <= len(x):
            whilec += 1
            log('\nFor window - {} \n\tstart: {} \twith\t x: {:.6f}'.format(whilec, R, x[R]))
            eranges = np.array([e for e in extremes if x[e] < x[R]])
            log('\tExtreme search range: \n\t\t{}'.format(eranges))
            direction = dict.fromkeys(eranges, 'N')
            log('\tDirection: Made all neutral("N")')


            for e in eranges:
                log('\n\t\tFor loop with "e" value: ',e)
                Rguess = x[e]
                Rcalc = x[R] - ww(max(y[R:e+1]))
                log('\t\tsearching for max between %d - %d'%(R, e))
                log('\t\tMax value in range is: {:.6f} at {}'.format(max(y[R:e+1]), R+np.argmax(y[R:e+1])))
                log('\t\tThe resulting Width: {}'.format(ww(max(y[R:e+1]))))
                log('\t\tRguess: {:.6f} \t Rcalc: {:.6f}'.format(Rguess, Rcalc))


                if Rguess > Rcalc:
                    direction[e] = 'R'
                    log('\t\tBound is to the right..\n\t\tcontinue..\n')
                    continue
                elif Rguess < Rcalc:
                    direction[e] = 'L'
                    log('\t\tBound is to the left..\n\t\tStopping direction sweep..')
                    break

            ir = e
            il = extremes[ narrow(extremes, e)[0] - 1]
            if il > R : il = il
            elif il <= R : il = R
            log('\n\t\tLeft: {} \t Right: {}\n'.format(il,ir))

            log(pd.DataFrame(np.c_[range(R,ir+1),x[R:ir+1], y[R:ir+1], [ww(ic) for ic in y[R:ir+1]]], columns=['Index', 'X', 'Y', 'WW']))

            inwhilec = 0
            while True:
                    inwhilec += 1
                    log('\n\t\tInner While: {}'.format(inwhilec))
                    #log(R)
                    im = math.floor((il+ir)/2)
                    if im == len(x)-1: break
                    Rg = x[im]
                    if R != im+1:
                        Rc = x[R] - ww(max(y[R:im+1]))
                        log('\t\t\tInitial il: {}\tim: {}\tir: {}'.format(il,im,ir))
                        log('\t\t\tsearching for max between %d - %d'%(R, im))
                        log('\t\t\tMax value in range is: {:.6f} at {}'.format(max(y[R:im+1]), R+np.argmax(y[R:im+1])))
                        log('\t\t\tThe resulting Width: {:.6f}'.format(ww(max(y[R:im+1]))))
                        log('\t\t\tMid: {}\t\tRc: {:.6f}\t\tRg: {:.6f}'.format(im,Rc,Rg))
                    else :
                        Rc = x[R] - ww(y[R])
                        log('\t\t\tInitial il: {}\tim: {}\tir: {}'.format(il,im,ir))
                        log('\t\t\tsearching for max between %d - %d'%(R, im))
                        log('\t\t\tMax value in range is: {:.6f} at {}'.format(y[R], R))
                        log('\t\t\tThe resulting Width: {:.6f}'.format(ww(y[R])))
                        log('\t\t\tMid: {}\t\tRc: {:.6f}\t\tRg: {:.6f}'.format(im,Rc,Rg))

                    if Rg > Rc:
                        log('\n\t\t\tRg > Rc: Rg is to the left of calculated\n\t\t\tContinue..\n')
                        il = im
                        log('\t\t\tMid point is new Left..')

                        if ir - il == 1 :
                            log('\t\t\tConsecutive points({},{}) have diff direction\n\t\t\tBreaking loop..\n'.format(il,ir))
                            log('\t\t\tY values of consecutive points are il: {:.6f} and ir {:.6f}\n\n'.format(y[il],y[ir]))
                            break
                        else: continue

                    elif Rg < Rc:
                        log('\n\t\t\tRg < Rc: Rg is to the right of calculated')
                        ir = im
                        log('\t\t\tMid point is new Right..')
                        if ir - il == 1:
                            log('\t\t\tConsecutive points ({},{}) have diff direction\n\t\t\tBreaking loop..\n'.format(il,ir))
                            log('\t\t\tY values of consecutive points are il: {:.6f} and ir {:.6f}\n\n'.format(y[il],y[ir]))
                            break

                    if Rc < x[-1] : break
                    if im == len(x)-1: break

            if im == len(x)-1: break

            if abs(Rc - x[il]) > abs(Rc - x[ir]) :
                R = ir
            elif abs(Rc - x[il]) < abs(Rc - x[ir]) :
                R = il


            log('\t\t\tFinal il: {}\tim: {}\tir: {}'.format(il,im,ir))
            windows.append(x[R])
            Rs.append(R)
            log('\t\t\tAppending {:.6f} as window end'.format(x[R]))
            log('\t\t\tR value for next iteration is {}'.format(R))
            log('\nWindow {} is between {:.6f} - {:.6f} at {} - {}'.format(whilec, windows[-2], windows[-1], Rs[-2], Rs[-1]))


            log('\n\nTotal number of windows = {}\n'.format(len(windows)-1))

        return np.flip(np.unique(np.array(windows))), Rs

    def verify_widths(self, x, y, windows, param_a, param_b):
        """
        Check every window against the width equation.

        Returns:
            tuple: ``(target_widths, target_positions)``: the width the equation
            gives for the largest gradient actually inside each window, and
            the boundary positions those widths would produce.
        """
        indices = [int(np.argmin(np.abs(x - position))) for position in windows]
        maximums = [max(y[np.arange(indices[i], indices[i + 1] + 1)]) for i in range(len(indices) - 1)]
        target_widths = [self.calculate_width(m, param_a, param_b) for m in maximums]
        target_positions = [position - width for width, position in zip(target_widths, windows[:-1])]
        target_positions.insert(0, x[0])
        return target_widths, target_positions

    def calculate_force_constants(self, windows, energy_barrier):
        """
        Force constant of every window, from ``K = 2 V / (w / 2)^2``, so that
        the restraint energy at the edge of each window equals ``energy_barrier``.

        The outermost boundaries are moved to the 'conv_min_last_window' and
        'conv_min_first_window' settings first.

        Args:
            windows (array): Boundary positions in descending order.
            energy_barrier (float): Parameter V.

        Returns:
            tuple: ``(force_constants, edges, midpoints)`` with the force
            constants and window centres in ascending order of position and
            ``edges`` the adjusted boundaries in descending order.
        """
        edges = np.array(windows, dtype=float)
        edges[0], edges[-1] = self.settings["conv_min_last_window"], self.settings["conv_min_first_window"]

        ascending = edges[::-1]
        force_constants = [2.0 * energy_barrier / (width / 2.0) ** 2 for width in np.diff(ascending)]
        midpoints = [(left + right) / 2 for left, right in zip(ascending[:-1], ascending[1:])]
        return force_constants, edges, midpoints

    def conventional_force_constant(self, energy_barrier):
        """Force constant a conventional window needs for the same ``energy_barrier``."""
        return energy_barrier * 2 / self.settings['conventional_window_width'] ** 2

    def calculate_sampling_times(self, windows, sampling_considered, equal_sampling=None,
                                 rc_start=None, rc_stop=None):
        """
        Distribute the sampling of the conventional scheme over the windows.

        The budget is ``sampling_considered`` ns for each of the
        'conventional_window_count' windows, scaled by the fraction of the
        conventional range that ``rc_start`` to ``rc_stop`` covers.

        Args:
            windows (array): Boundary positions in descending order.
            sampling_considered (float): Sampling per conventional window in ns.
            equal_sampling (bool, optional): Same time for every window (True)
                or time in proportion to window width (False). Default is the
                'equal_sampling' setting.
            rc_start, rc_stop (float, optional): Range of the reaction
                coordinate. Default: the conventional first and last window.

        Returns:
            list: Sampling time in ns per window, in ascending order of position.
        """
        s = self.settings
        equal_sampling = s['equal_sampling'] if equal_sampling is None else equal_sampling
        rc_start = s["conv_min_first_window"] if rc_start is None else rc_start
        rc_stop = s["conv_min_last_window"] if rc_stop is None else rc_stop

        conventional_range = ((s["conv_min_last_window"] + s["conventional_window_width"])
                              - (s["conv_min_first_window"] - s["conventional_window_width"]))
        total = ((rc_stop - rc_start) / conventional_range) * (s['conventional_window_count'] * sampling_considered)

        count = len(windows) - 1
        if equal_sampling:
            times = list(np.full((count,), float(total / count)))
        else:
            widths = np.diff(np.array(windows))
            times = [(fraction * total) for fraction in [w / sum(widths) for w in widths]]
        return times[::-1]

    def build(self, x, y, extremes, param_a, param_v, sampling_considered, param_b=None,
              equal_sampling=None, rc_start=None, rc_stop=None, log=None):
        """
        Windows, force constants and sampling times for one parameter combination.

        Args:
            x, y, extremes: Output of :func:`pmf_to_points`.
            param_a (float): Parameter A, how quickly windows narrow with the gradient.
            param_v (float): Parameter V, the restraint energy at a window edge.
            sampling_considered (float): Sampling per conventional window in ns.
            param_b (float, optional): Parameter B, the widest window allowed.
                Default is the 'param_B' setting.
            equal_sampling, rc_start, rc_stop: See :meth:`calculate_sampling_times`.
            log (callable, optional): Receives the step-by-step messages.

        Returns:
            dict: ``count`` (number of windows); ``left``, ``middle``, ``right``,
            ``force_constants`` and ``sampling_times`` (one entry per window, in
            ascending order of position); ``table`` (the same five columns as
            one array); ``windows`` (boundaries as found, descending) and
            ``edges`` (boundaries with the outermost two moved to the
            conventional range, descending).
        """
        param_b = self.settings['param_B'] if param_b is None else param_b

        windows, indices = self.find_windows(x, y, extremes, param_a, param_b, log=log)
        force_constants, edges, midpoints = self.calculate_force_constants(windows, param_v)
        sampling_times = self.calculate_sampling_times(windows, sampling_considered, equal_sampling,
                                                       rc_start, rc_stop)

        left, right = np.flip(edges)[:-1], np.flip(edges)[1:]
        table = np.c_[left, np.array(midpoints), right, force_constants, np.array(sampling_times)]
        return {'count': len(windows) - 1,
                'left': table[:, 0], 'middle': table[:, 1], 'right': table[:, 2],
                'force_constants': table[:, 3], 'sampling_times': table[:, 4],
                'table': table, 'windows': windows, 'edges': edges, 'indices': indices,
                'param_a': param_a, 'param_b': param_b, 'param_v': param_v}


class _WindowFigures:
    """The diagnostic figures :func:`cowboe` writes for one parameter combination."""

    def __init__(self, settings, outdir, location, param_a, param_b):
        self.s = settings
        self.viz = Visualizer(settings)
        self.outdir = outdir
        self.location = location
        self.tag = '%.4f_%.4f' % (param_a, param_b)
        self.title = 'A = %.4f & B = %.4f' % (param_a, param_b)

    def _out(self, stem, folder=None):
        return os.path.join(self.outdir if folder is None else folder, self.viz.filename(stem))

    def initial_guess(self, x, y, extremes, crest, trough):
        plt.plot(x[::-1], y[::-1])
        plt.plot(x[extremes], y[extremes], '*', c='k')
        plt.ylabel(r'$\Delta$ PMF')
        plt.xlabel(self.s['reaction_coordinate_unit'])
        for position in x[trough]:
            plt.axvline(position, ls='--', c='r')
        for position in x[crest]:
            plt.axvline(position, ls='--', c='g')
        plt.xlim((x[-1] - 1, x[0] + 1))
        self.viz.apply_axis_limits(yticks=False)
        self.viz.save_figure(self._out('up and down_' + self.tag))

    def window_distribution(self, x, y, windows):
        plt.plot(x[::-1], y[::-1])
        for position in windows:
            plt.axvline(position, ls='--', c='r')
        self.viz.apply_axis_limits()
        self.viz.label_axes(r'$\Delta$ PMF')
        self.viz.save_figure(self._out('windowdist_' + self.tag, self.location))

    def sampling(self, sampling_times):
        plt.plot(sampling_times, 'r^--')
        plt.xlim(-0.25, len(sampling_times) - 0.25)
        plt.ylabel('ns', fontsize=14, weight='bold')
        plt.xlabel('Windows', fontsize=14, weight='bold')
        plt.title(self.title + ' - sampling/window')
        self.viz.save_figure(self._out('sampling_' + self.tag))

    def alignment(self, x, y, windows, target_positions):
        plt.plot(x[::-1], y[::-1])
        for position in windows:
            plt.axvline(position, ls='--', c='r')
        plt.xticks(windows, rotation=90)
        plt.xlim((x[-1] - 1, x[0] + 1))
        for position in target_positions:
            plt.axvline(position, ls='--', c='g')
        plt.ylabel(r'$\Delta$ PMF')
        plt.xlabel(self.s['reaction_coordinate_unit'])
        self.viz.save_figure(self._out('alligned_' + self.tag))

    def width_errors(self, x, windows, target_widths):
        spacing = abs(np.diff(x)[0])
        plt.axhline(y=spacing, linestyle='--', c='r')
        plt.axhline(y=np.diff(x)[0], linestyle='--', c='r')
        errors = list(target_widths - abs(np.diff(windows)))
        # the last window ends where the data ends, not where the equation puts it
        plt.plot(errors[:-1] if abs(errors[-1]) > spacing else errors, marker='*', c='k', markersize=8)
        plt.xticks(np.arange(0, len(windows) - 1))
        plt.title('diff. cowboe vs. brute')
        self.viz.save_figure(self._out('difference_' + self.tag), tight=True, dpi=None)

    def potentials(self, edges, force_constants, energy_barrier, conventional_k):
        s = self.s
        unit = s["reaction_coordinate_unit"]

        def parabola(k, left, right):
            positions = np.linspace(left, right, 100)
            middle = (right + left) / 2
            plt.plot(positions, [0.5 * k * (p - middle) ** 2 for p in positions])
            plt.axvline(middle, linestyle='-.', linewidth=0.5, c='k')
            return middle

        # one conventional window
        positions = np.linspace(-0.5, 0.5, 100)
        potential = [0.5 * conventional_k * (0 - p) ** 2 for p in positions]
        plt.plot(positions, potential)
        plt.axvline(0.0, linestyle='-.', c='k')
        plt.axvline(-0.5, linestyle='--', c='r')
        plt.axvline(0.5, linestyle='--', c='r')
        plt.axhline(potential[0], linestyle=':', c='g')
        plt.ylabel(r'$\Delta$ U')
        plt.xlabel(unit)
        plt.title('conventional harmonic potential')
        self.viz.save_figure(self._out('nativepotential'), dpi=None)

        # the new windows
        ascending = edges[::-1]
        for k, left, right in zip(force_constants, ascending[:-1], ascending[1:]):
            parabola(k, left, right)
        plt.axhline(energy_barrier, linestyle='--', c='r')
        if s['xlim'] is not None:
            plt.xticks(range(int(s['xlim'][0]), int(s['xlim'][1]) + 2, 2))
            plt.xlim(s['xlim'])
        plt.yticks(np.linspace(0, 1.0, 6))
        plt.ylabel(r'U (kcal/mol)', fontweight='bold')
        plt.ylim((0, energy_barrier))
        plt.xlabel(unit, fontweight='bold')
        self.viz.save_figure(self._out('potentialwellcowboe_' + self.tag, self.location))

        # all conventional windows
        width = s["conventional_window_width"]
        middles = [parabola(conventional_k, m - width, m + width)
                   for m in np.arange(s["conv_min_first_window"], s["conv_min_last_window"] + 0.1, width)]
        plt.axhline(0.5 * conventional_k * width ** 2, linestyle='--', c='r')
        plt.xticks(middles, rotation=90)
        plt.ylabel(r'$\Delta$ U')
        plt.xlabel(unit)
        plt.title('conventional potential')
        self.viz.save_figure(self._out('native_window_potential_all_' + self.tag), dpi=None)

        # width and force constant per window
        widths = np.diff(ascending)
        fig, (ax1, ax2) = plt.subplots(2, sharex=True, figsize=(10, 5))
        ax1.bar(np.arange(len(widths)), widths, color='r')
        ax2.bar(np.arange(len(widths)), force_constants, color='g')
        ax1.set(ylabel='Width')
        ax2.set(ylabel='K')
        plt.xticks(np.arange(len(widths)))
        plt.xlabel('Window')
        ax1.set_title('Windows/force constant - cowboe')
        self.viz.save_figure(self._out('new_window_potential_' + self.tag), dpi=None)


def cowboe(param_a=None, param_v=None, sampling_considered=None, name=None, subtype=None,
           location=None, param_b=None, equal_sampling=None, rc_start=None, rc_stop=None, **legacy):
    """
    cowboe algorithm for iteration and window selection.

    Builds the windows for one parameter combination with
    :class:`WindowCalculator` and writes the window table, a log and the
    diagnostic figures to a folder called ``name`` in the current directory.

    Args:
        param_a (float): Optimization parameter 'A' for the NM algorithm and
            parameter 1 of cowboe. (Before 1.2: ``A``.)
        param_v (float): Optimization parameter for the NM algorithm which
            controls the energy barrier. (Before 1.2: ``V``.)
        sampling_considered (float): Sampling considered for each window in
            the conventional method in nano seconds, e.g. 8. (Before 1.2: ``sc``.)
        name (str): Name of the point being evaluated.
        subtype (str, optional): Name of the sub type of the system. Kept for
            record keeping only.
        location (str): Location of the pickled variable file created from the
            test file by :func:`pmf_to_points`.
        param_b (float, optional): Parameter 'B' of the cowboe equation.
            Default is the 'param_B' setting. (Before 1.2: ``B``.)
        equal_sampling (bool, optional): True gives every window the same
            sampling time, False distributes it in proportion to the window
            width. Default is the 'equal_sampling' setting.
        rc_start (float, optional): Start of the reaction coordinate range used
            for the sampling budget. Default is the 'conv_min_first_window'
            setting. (Before 1.2: ``rcstart``.)
        rc_stop (float, optional): End of that range. Default is the
            'conv_min_last_window' setting. (Before 1.2: ``rcstop``.)

    Returns:
        dict: The result of :meth:`WindowCalculator.build` plus ``folder`` (the
        output folder) and ``file`` (the window table: left, middle, right,
        force constant and sampling time per window).
    """
    args = legacy_arguments(
        'cowboe', legacy,
        {'A': 'param_a', 'B': 'param_b', 'V': 'param_v', 'sc': 'sampling_considered',
         'rcstart': 'rc_start', 'rcstop': 'rc_stop'},
        {'param_a': param_a, 'param_b': param_b, 'param_v': param_v,
         'sampling_considered': sampling_considered, 'rc_start': rc_start, 'rc_stop': rc_stop})
    A, V, sc = args['param_a'], args['param_v'], args['sampling_considered']
    require('cowboe', param_a=A, param_v=V, sampling_considered=sc, name=name, location=location)

    settings = SETTINGS["common"]
    B = settings['param_B'] if args['param_b'] is None else args['param_b']
    location = os.path.abspath(location)
    outdir = FileHandler.ensure_directory(name)

    x, y, extremes, extreme_values, crest, trough, bounds = FileHandler.load_pickle(
        os.path.join(location, 'variables.pkl'))

    calculator = WindowCalculator(settings)
    figures = _WindowFigures(settings, outdir, location, A, B)
    figures.initial_guess(x, y, extremes, crest, trough)

    log_file = os.path.join(outdir, 'LOG_%.4f_%.4f.txt' % (A, B))
    with open(log_file, 'w') as log_handle:
        def log(*messages, **kwargs):
            print(*messages, file=log_handle, **kwargs)

        result = calculator.build(x, y, extremes, A, V, sc, param_b=B, equal_sampling=equal_sampling,
                                  rc_start=args['rc_start'], rc_stop=args['rc_stop'], log=log)
        windows, edges = result['windows'], result['edges']
        target_widths, target_positions = calculator.verify_widths(x, y, windows, A, B)

        widths = abs(np.diff(windows))
        summary = [
            pd.DataFrame(np.c_[np.flip(target_widths), np.flip(widths), np.flip(target_widths - widths)],
                         columns=['Theoritical', 'Actual', 'diff']),
            pd.DataFrame(np.c_[np.flip(target_positions), np.flip(windows), np.flip(edges)],
                         columns=['Theoritical', 'Actual', 'For K']),
            pd.DataFrame(np.c_[range(result['count']), result['force_constants']],
                         columns=['Window', 'Force constant']),
            '\nTotal number of windows = {}\n'.format(result['count']),
            pd.DataFrame(result['table'],
                         columns=['Left', 'Middle', 'Right', 'Force constant', 'Sampling time']),
        ]
        for item in summary:
            log('\n', item)
            print('\n', item)

    figures.window_distribution(x, y, windows)
    figures.sampling(result['sampling_times'])
    figures.alignment(x, y, windows, target_positions)
    figures.width_errors(x, windows, target_widths)
    figures.potentials(edges, result['force_constants'], V, calculator.conventional_force_constant(V))

    np.savetxt(os.path.join(outdir, 'K-{}-{}.txt'.format(A, B)),
               np.c_[range(result['count']), result['force_constants']])

    stem = os.path.join(outdir, 'A={}_B={}_V={}'.format(A, B, V))
    np.savetxt(stem + '.txt', result['table'],
               header='Total number of windows = {}\nSampling time considered = {} ns - for {} windows\n\
               left\tmiddle\tright\tforce constant\tSampling time'.format(
                   result['count'], sc, settings['conventional_window_count']))
    np.save(stem, result['table'])

    print('\nDone!')

    result.update(folder=outdir, file=stem + '.txt', log=log_file, name=name, subtype=subtype)
    return result
