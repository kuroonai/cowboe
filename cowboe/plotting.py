"""Figure helpers: the shared :class:`Visualizer` and the single-PMF :class:`PMFPlotter`."""

import matplotlib
import numpy as np
from matplotlib import pyplot as plt

from ._utils import FileHandler, quiet_show
from .settings import SETTINGS

__all__ = ['Visualizer', 'PMFPlotter']

matplotlib.rc('font', weight='bold', size=12)


class Visualizer:
    """
    Figure conventions shared by all cowboe plots: axis labels, axis limits,
    file format and saving.

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]

    def filename(self, stem):
        """``stem`` with the configured figure extension."""
        return '{}.{}'.format(stem, self.settings['fig_extension'])

    def save_figure(self, filename, dpi=300, tight=True):
        """Save the current figure, show it on interactive backends, and close it."""
        if tight:
            plt.savefig(filename, bbox_inches='tight', dpi=dpi)
        else:
            plt.savefig(filename, dpi=dpi)
        quiet_show(plt)
        plt.close()
        return filename

    def apply_axis_limits(self, yticks=True):
        """
        Apply the 'xlim' and 'ylim' settings to the current plot. A value of
        None leaves that axis to matplotlib's autoscaling.
        """
        xlim, ylim = self.settings['xlim'], self.settings['ylim']
        if xlim is not None:
            plt.xlim(xlim)
        if ylim is not None:
            plt.ylim(ylim)
            if yticks:
                plt.yticks(range(int(ylim[0]), int(ylim[1] + 2.0), 2))

    def label_axes(self, ylabel=None, fontsize=14):
        """Label x with the reaction coordinate and y with ``ylabel`` (default: the PMF unit)."""
        plt.xlabel(self.settings['reaction_coordinate_unit'], fontsize=fontsize, weight='bold')
        plt.ylabel(self.settings['PMF_unit'] if ylabel is None else ylabel, fontsize=fontsize, weight='bold')

    def curve_pair(self, x, original, fitted, ylabel, output_path, legend=True):
        """Plot an original curve with its fitted (smoothed) version."""
        marks = dict(ms=self.settings['marker_size'], markevery=self.settings['mark_every'])
        plt.plot(x, original, c='r', label='original', marker='^', **marks)
        plt.plot(x, fitted, c='g', label='fitted', marker='s', **marks)
        self.label_axes(ylabel)
        self.apply_axis_limits()
        if legend:
            plt.legend(loc='best')
        return self.save_figure(output_path)

    def plot_pmf_and_fit(self, x_data, y_data, y_fit, output_path):
        """Test PMF with its polynomial fit."""
        return self.curve_pair(x_data, y_data, y_fit, r'PMF F($\xi$) (kcal/mol)', output_path)

    def plot_gradient(self, x_data, y_original, y_fitted, output_path):
        """Absolute gradient of the test PMF and of its polynomial fit."""
        return self.curve_pair(x_data, y_original, y_fitted,
                               r'dF($\xi$)/d$\xi$ (kcal/mol/$\AA$)', output_path, legend=False)

    def plot_window_guess(self, x, y, extremes, crest, trough, output_path, limits=True):
        """Gradient with its extreme points, the starting guess of the window search."""
        plt.plot(x[::-1], y[::-1])
        plt.plot(x[extremes], y[extremes], '*', c='k')
        self.label_axes(r'$\Delta$ PMF')
        for position in x[trough]:
            plt.axvline(position, ls='-.', c='r')
        for position in x[crest]:
            plt.axvline(position, ls='--', c='g')
        if limits:
            self.apply_axis_limits()
        return self.save_figure(output_path)

    def plot_curve(self, data, label, marker=None, color=None, linestyle=None, mfc='none'):
        """Add one PMF (array of coordinate, free energy, error) to the current plot."""
        x, y, error = data[:, 0], data[:, 1], data[:, 2]
        style = dict(lw=1.5, label=label)
        if marker is not None:
            style.update(marker=marker, c=color, ls=linestyle, mfc=mfc,
                         markevery=self.settings['mark_every'], ms=self.settings['marker_size'])
        if self.settings['error_bar']:
            plt.errorbar(x, y, yerr=error, capsize=2, errorevery=self.settings['error_every'],
                         elinewidth=1.5, **style)
        else:
            plt.plot(x, y, **style)


class PMFPlotter:
    """
    Plot of a single PMF.

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]
        self.visualizer = Visualizer(self.settings)

    def plot_pmf(self, pmf_file, name, splice=0):
        """
        Plot the PMF in ``pmf_file`` and save it as ``name`` with the
        configured figure extension.

        Args:
            pmf_file (str): Free energy file (WHAM output).
            name (str): Name to save the figure with.
            splice (int): Number of leading rows to skip.

        Returns:
            str: Name of the figure file.
        """
        data = FileHandler.load_pmf(pmf_file)[splice:]
        self.visualizer.plot_curve(np.asarray(data), 'PMF-I')
        self.visualizer.label_axes()
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        return self.visualizer.save_figure(self.visualizer.filename(name))
