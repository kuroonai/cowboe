"""Comparison of PMF curves: overlays, differences and the fitness of a test PMF."""

import os
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from ._utils import FileHandler, trapz
from .plotting import Visualizer
from .settings import SETTINGS

__all__ = ['ComparisonAnalyzer']


class ComparisonAnalyzer:
    """
    Compares PMF files.

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]
        self.visualizer = Visualizer(self.settings)

    # ------------------------------------------------------------------ plots
    def compare_pmfs(self, pmf_files, name, splices=None, markzero=False, markers=None,
                     colors=None, linestyles=None, mfc='none', lloc='outside'):
        """
        Plot several PMF curves on one figure.

        Args:
            pmf_files (list): Names of the PMF files to be plotted.
            name (str): Name to save the figure with.
            splices (list, optional): For each file, the number of leading rows
                to skip. Default: none skipped.
            markzero (bool): Mark y = 0 with a dashed line.
            markers, colors, linestyles (list, optional): matplotlib styles, one
                per curve. Default: the settings of the same names.
            mfc (str): Marker face color.
            lloc (str): Legend location, 'inside' or 'outside'.

        Returns:
            str: Name of the figure file.
        """
        s = self.settings
        count = len(pmf_files)
        splices = [0] * count if splices is None else splices
        markers = (s['markers'] if markers is None else markers)[:count]
        colors = (s['colors'] if colors is None else colors)[:count]
        linestyles = list(np.resize(s['linestyles'] if linestyles is None else linestyles, count))

        for pmf_file, splice, marker, color, linestyle in zip(pmf_files, splices, markers, colors, linestyles):
            label = os.path.splitext(Path(pmf_file).name)[0]
            data = FileHandler.load_pmf(pmf_file)[splice:]
            self.visualizer.plot_curve(data, label, marker=marker, color=color, linestyle=linestyle, mfc=mfc)

        self.visualizer.label_axes()
        if markzero:
            plt.axhline(y=0.0, ls='--', c='r')
        self.visualizer.apply_axis_limits()

        if lloc == 'inside':
            plt.legend(loc='best')
        else:
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        return self.visualizer.save_figure(self.visualizer.filename(name))

    def plot_difference(self, pmf1, pmf2, name):
        """
        Plot two PMF curves and the absolute difference between them. Only the
        reaction coordinate values present in both files are used.

        Args:
            pmf1, pmf2 (str): Names of the two PMF files.
            name (str): Name to save the figures with.

        Returns:
            dict: ``coordinate``, ``difference`` (absolute, per coordinate) and
            ``mean`` (mean of the finite differences).
        """
        label1, label2 = Path(pmf1).name.split('.')[0], Path(pmf2).name.split('.')[0]
        data1, data2 = FileHandler.load_pmf(pmf1), FileHandler.load_pmf(pmf2)

        # keeping only the reaction coordinate values present in both files
        _, index1, index2 = np.intersect1d(np.round(data1[:, 0], 6), np.round(data2[:, 0], 6),
                                           return_indices=True)
        if len(index1) == 0:
            raise ValueError('The two PMF files have no reaction coordinate values in common.')
        data1, data2 = data1[index1], data2[index2]

        def finish(filename):
            self.visualizer.label_axes()
            plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            self.visualizer.save_figure(self.visualizer.filename(filename))

        self.visualizer.plot_curve(data1, label1)
        self.visualizer.plot_curve(data2, label2)
        finish(name)

        difference = np.abs(data1[:, 1] - data2[:, 1])
        mean = float(np.ma.masked_invalid(difference).mean())
        plt.plot(data1[:, 0], difference, label='diff', marker='s', c='r')
        plt.axhline(y=mean, ls='--', c='k', label='mean = {}'.format(round(mean, 4)))
        finish('Diff-{}'.format(name))

        return {'coordinate': data1[:, 0], 'difference': difference, 'mean': mean}

    # ---------------------------------------------------------------- fitness
    def calculate_pmf_difference(self, test_file, bench_file, from_min=True):
        """
        Fitness of a test PMF: its deviation from a benchmark PMF.

        Args:
            test_file (str): Name of the pmf curve being tested.
            bench_file (str): Name of the benchmark pmf curve.
            from_min (bool): Consider the error only after the minimum
                positions, i.e. from the coordinate where the pmf is 0.

        Returns:
            dict: ``'absolute maximum deviation'``, ``'maximum position'``,
            ``'absolute integral error'``, ``'x range'`` and
            ``'Normalized area'`` (the integral error divided by the range).
        """
        clean_test, clean_bench = self._clean_files(test_file, bench_file, from_min)
        distance, area, xmin, xmax, position = self._calculate_area_difference(clean_test, clean_bench)
        normalized = area / (xmax - xmin)

        print('\nAbsolute maximum deviation : {:.4f}\n\tIt is at x={:.4f}\nAbsolute integral error: {:.4f}\n'
              '\tIt is between x=[{},{}]\nThe normalized area : {:.4f}\n'.format(
                  distance, position, area, xmin, xmax, normalized))

        return {'absolute maximum deviation': round(float(distance), 4),
                'maximum position': round(float(position), 4),
                'absolute integral error': round(float(area), 4),
                'x range': [float(xmin), float(xmax)],
                'Normalized area': round(float(normalized), 4)}

    @staticmethod
    def _clean_files(test_file, bench_file, from_zero):
        """Write copies of both PMFs restricted to their common, finite grid."""
        test = np.loadtxt(test_file, dtype=np.float32, delimiter='\t', comments='#')
        bench = np.loadtxt(bench_file, dtype=np.float32, delimiter='\t', comments='#')

        # Make sure the first column values match and are of the same length
        common = np.intersect1d(test[:, 0], bench[:, 0], assume_unique=True)
        test = test[np.isin(test[:, 0], common)]
        bench = bench[np.isin(bench[:, 0], common)]

        if from_zero:
            # Start both from the row where the free energy is 0
            start = max(np.argmax(test[:, 1] == 0.0), np.argmax(bench[:, 1] == 0.0))
            test, bench = test[start:], bench[start:]

        # Remove rows with NaN or Inf values in the second column
        mask = np.isfinite(test[:, 1]) & np.isfinite(bench[:, 1])
        test, bench = test[mask], bench[mask]

        names = ['clean_{}'.format(Path(test_file).name), 'clean_{}'.format(Path(bench_file).name)]
        for filename, data in zip(names, (test, bench)):
            np.savetxt(filename, data, fmt='%.6f\t%.6f\t%.6f\t%.6f\t%.6f', delimiter='\t')
        return names

    def _calculate_area_difference(self, test_file, bench_file):
        """Maximum and integrated deviation between two cleaned PMF files, with figures."""
        s = self.settings
        test = np.loadtxt(test_file, delimiter='\t')
        bench = np.loadtxt(bench_file, delimiter='\t')
        x, test_y, bench_y = test[:, 0], test[:, 1], bench[:, 1]

        deviation = np.abs(test_y - bench_y)
        max_distance = np.max(deviation)
        max_pos = np.argmax(deviation)
        # absolute area between the curves using the trapezoidal rule
        area = trapz(deviation, x)

        def curves():
            fig, ax = plt.subplots()
            style = dict(lw=1.5, markevery=s['mark_every'], ms=s['marker_size'], mfc="none")
            ax.plot(x, test_y, color='blue', label='Test', marker='s', **style)
            ax.plot(x, bench_y, color='k', label='Benchmark', marker='o', **style)
            return fig, ax

        def note(ax, text):
            ax.annotate(text, (max(x) - 0.5, min(bench_y) + 2), textcoords="axes fraction",
                        xytext=(0.6, 0.04), ha='center',
                        bbox=dict(boxstyle='round,pad=0.2', fc='red', alpha=0.25), fontsize=11)

        fig, ax = curves()
        ax.annotate("", xy=(x[max_pos], test_y[max_pos]), xytext=(x[max_pos], bench_y[max_pos]),
                    arrowprops=dict(arrowstyle='<->', color='black', lw=1.5), annotation_clip=False)
        note(ax, 'max. deviation = {:.2f} kcal/mol'.format(max_distance))
        ax.legend()
        plt.savefig(self.visualizer.filename('maximum_local_deviation'), bbox_inches='tight', dpi=300)
        plt.close(fig)

        fig, ax = curves()
        ax.fill_between(x, test_y, bench_y, color=s['fill_color'], alpha=0.25, interpolate=True)
        note(ax, r'integral_of_deviation = {:.2f} kcal $\AA$/mol'.format(area))
        plt.savefig(self.visualizer.filename('integral_of_deviation'), bbox_inches='tight', dpi=300)
        plt.close(fig)

        return max_distance, area, min(x), max(x), x[max_pos]
