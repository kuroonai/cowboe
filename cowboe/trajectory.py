"""Checks on umbrella sampling trajectories: convergence, window overlap, truncation."""

import os
import shutil
from math import erf, fabs, log, sqrt

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import ks_2samp

from ._utils import FileHandler
from .plotting import Visualizer
from .settings import SETTINGS

__all__ = ['KSAnalyzer', 'OverlapAnalyzer', 'TrajectoryProcessor']


def _kde(data, **kwargs):
    """Kernel density estimate of a trajectory's reaction coordinate values."""
    sns.kdeplot(x=np.asarray(data, dtype=float), **kwargs)


class KSAnalyzer:
    """
    Kolmogorov-Smirnov convergence test of each window's sampling.

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]
        self.visualizer = Visualizer(self.settings)

    def analyze_distributions(self, location, listfile, percentage):
        """
        Computes the Kolmogorov-Smirnov statistic between each window's full
        trajectory and its first ``percentage`` percent. The null hypothesis is
        that the two samples come from the same distribution: if the p-value is
        large or the KS statistic is small, it cannot be rejected, i.e. the
        extra sampling did not change the distribution.

        Args:
            location (str): Folder with the trajectory files of a given point.
            listfile (str): File listing the trajectory files in ascending
                order of windows. Can be the wham metadata file.
            percentage (float): Percentage of the sampling to compare with the
                whole, e.g. 80.

        Returns:
            dict: ``files``, ``p_values`` and ``ks_statistics`` (one entry per
            window) and ``critical_value`` (the statistic above which the null
            hypothesis is rejected, for the last window's sample sizes).
        """
        loc = os.path.abspath(location)
        files = FileHandler.read_listfile(loc, listfile)
        print("\nFound {} individual window's trajectories in the folder".format(
            len(FileHandler.trajectory_files(loc))))

        p_values, ks_statistics, critical_value = [], [], None
        for window, trajfile in enumerate(files):
            data = FileHandler.load_coordinate(loc, trajfile)
            subset = data[:int(round(len(data) * float(percentage) / 100.0))]
            n1, n2 = len(data), len(subset)
            critical_value = float(self.settings["KS_coefficient_D"] * np.sqrt((n1 + n2) / (n1 * n2)))
            statistic, p_value = ks_2samp(data, subset)
            p_values.append(float(p_value))
            ks_statistics.append(float(statistic))
            print('\n Window {} :\n\tp:\t{}\n\tKS:\t{}\n'.format(window, p_value, statistic))
            self._plot_distributions(window, data, subset, loc)

        self._plot_bars(p_values, 0.05, 'g', 'pvalues', loc)
        self._plot_bars(ks_statistics, critical_value, 'r', 'KS-statistics', loc)

        return {'files': files, 'p_values': p_values, 'ks_statistics': ks_statistics,
                'critical_value': critical_value}

    def _plot_distributions(self, window, data, subset, output_dir):
        _kde(data)
        _kde(subset)
        plt.xlabel(self.settings["reaction_coordinate_unit"])
        plt.ylabel('pdf')
        self.visualizer.save_figure(os.path.join(output_dir, self.visualizer.filename('dist_{}'.format(window))))

    def _plot_bars(self, values, threshold, color, stem, output_dir):
        fig = plt.figure()
        ax = fig.add_axes([0, 0, 1, 1])
        ax.bar(range(len(values)), values)
        if threshold is not None:
            ax.axhline(y=threshold, ls='--', c=color)
        plt.xlabel('windows')
        plt.xticks(range(len(values)))
        self.visualizer.save_figure(os.path.join(output_dir, self.visualizer.filename(stem)))


class OverlapAnalyzer:
    """
    Overlap between the distributions of neighbouring windows.

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]
        self.visualizer = Visualizer(self.settings)

    def calculate_overlap(self, location, name, listfile, distplot=False):
        """
        Calculates the coefficient of overlap (OVL) between the distributions
        of neighbouring windows, treating each as a normal distribution.

        Args:
            location (str): Folder with the trajectory files of a given point.
            name (str): Name for the calculation (generally the name of the point).
            listfile (str): File listing the trajectory files in ascending
                order of windows. Can be the wham metadata file.
            distplot (bool): Also plot each pair of neighbouring distributions.

        Returns:
            numpy.ndarray: Symmetric matrix of overlap coefficients: 1 on the
            diagonal, the coefficient for neighbouring windows, 0 elsewhere.
            Also saved as ``OVL-<name>.txt`` and ``.npy`` in the current directory.
        """
        loc = os.path.abspath(location)
        files = FileHandler.read_listfile(loc, listfile)
        count = len(FileHandler.trajectory_files(loc))
        print("\nFound {} individual window's trajectories in the folder".format(count))

        samples = [FileHandler.load_coordinate(loc, trajfile) for trajfile in files]

        for sample in samples:
            _kde(sample, linewidth=2)
        self._label()
        self.visualizer.save_figure(os.path.join(loc, self.visualizer.filename('distribution-kde-{}'.format(name))))

        matrix = np.zeros((count, count))
        for i in range(len(samples)):
            matrix[i][i] = 1.0
            j = i + 1
            if j >= min(count, len(samples)):
                continue
            output = self._calculate_distribution_overlap(samples[i], samples[j], i, j, distplot, loc)
            matrix[i][j] = matrix[j][i] = output
            if output != 0.0:
                print('\n\tOverlap coefficient between Window %d and %d is: %f' % (i, j, output))

        np.savetxt('OVL-%s.txt' % name, matrix, fmt='%.6f')
        matrix = np.loadtxt('OVL-%s.txt' % name)
        np.save('OVL-{}.npy'.format(name), matrix)

        plt.matshow(matrix, cmap='plasma', interpolation='nearest')
        plt.colorbar()
        plt.clim(0, 1)
        self.visualizer.save_figure(os.path.join(loc, 'OVL-{}.jpg'.format(name)))

        return matrix

    def _label(self):
        plt.xlabel(self.settings["reaction_coordinate_unit"], fontsize=14, weight='bold')
        plt.ylabel('probability density function', fontsize=14, weight='bold')

    def _calculate_distribution_overlap(self, sample1, sample2, i, j, distplot, output_dir):
        """Overlap coefficient of two samples, each treated as a normal distribution."""
        def cdf(sample, value):
            "Cumulative distribution function.  P(X <= x)"
            return 0.5 * (1.0 + erf((value - np.mean(sample)) / (np.std(sample) * sqrt(2.0))))

        x, y = np.array(sorted(sample1)), np.array(sorted(sample2))
        m1, m2 = np.mean(x), np.mean(y)
        s1, s2 = np.std(x), np.std(y)
        v1, v2 = np.var(x), np.var(y)
        if (s2, m2) < (s1, m1):
            x, y = y, x
        dv = v2 - v1
        dm = fabs(m2 - m1)
        a = m1 * v2 - m2 * v1
        b = s1 * s2 * sqrt(dm ** 2.0 + dv * log(v2 / v1))
        # the two points where the normal densities intersect
        x1 = (a + b) / dv
        x2 = (a - b) / dv

        if distplot:
            plt.subplots()
            sns.histplot(x=np.asarray(sample1, dtype=float), label='window %d' % i, color='r', kde=True, stat='density')
            sns.histplot(x=np.asarray(sample2, dtype=float), label='window %d' % j, color='b', kde=True, stat='density')
            self._label()
            self.visualizer.save_figure(
                os.path.join(output_dir, self.visualizer.filename('windows-{}&{}'.format(i, j))))

        output = 1.0 - (fabs(cdf(y, x1) - cdf(x, x1)) + fabs(cdf(y, x2) - cdf(x, x2)))
        return round(output, 4)


class TrajectoryProcessor:
    """Manipulation of trajectory files."""

    @staticmethod
    def slice_trajectories(location, name, percentage, start=0, listfile=None):
        """
        Slices the trajectories and creates new trajectory files with the given
        percentage of the total sampling.

        Args:
            location (str): Folder with the trajectory files of a given point.
            name (str): Name of the point.
            percentage (float): Percentage of the sampling (points) to keep.
            start (int): Index of the first point to keep; 0 starts from the beginning.
            listfile (str, optional): Metadata file to copy next to the new
                trajectories. Default is the wham 'metadatafile' setting.

        Returns:
            str: Folder holding the sliced trajectories.
        """
        loc = os.path.abspath(location)
        listfile = SETTINGS["wham"]["metadatafile"] if listfile is None else listfile

        folder = FileHandler.ensure_directory(
            os.path.join(loc, '{}_{}_percentage_{}'.format(name, percentage, start)))

        for trajfile in FileHandler.trajectory_files(loc):
            data = np.genfromtxt(os.path.join(loc, trajfile))
            stop = start + int(round(len(data) * percentage / 100.0))
            np.savetxt(os.path.join(folder, trajfile), data[start:stop])
        shutil.copy(os.path.join(loc, listfile), folder)

        return folder
