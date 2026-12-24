"""
Nelder-Mead simplex optimization of the cowboe parameters.

cowboe cannot evaluate a parameter combination by itself (that takes a set of
simulations), so these classes do not run the optimization. They propose the
candidate moves for the current simplex; the user evaluates the chosen point
and comes back with the next simplex.

:class:`GeneralizedNelderMead` works for any number of parameters.
:class:`NelderMead` is the two-parameter (A, V) case with figures, and
:class:`NMProgressAnalyzer` and :class:`SurfacePlotter` visualize its history.
"""

import math
import os
from datetime import datetime

import numpy as np
from matplotlib import animation, cm
from matplotlib import pyplot as plt
from PIL import Image

from ._utils import FileHandler, quiet_show
from .plotting import Visualizer
from .settings import SETTINGS

__all__ = ['GeneralizedNelderMead', 'NelderMead', 'NMProgressAnalyzer', 'SurfacePlotter',
           'create_progress_file']

_LOG = (np.log, np.exp)


class GeneralizedNelderMead:
    """
    Candidate Nelder-Mead moves for a simplex in any number of dimensions.

    For n parameters the simplex has n + 1 vertices. Lower fitness is better.

    Args:
        settings (dict, optional): Settings to use instead of
            ``SETTINGS['common']``. The coefficients are 'NM_alpha'
            (reflection), 'NM_gamma' (expansion), 'NM_beta' (contraction) and
            'NM_delta' (shrink).

    Example, three parameters (A, B, V) with A optimized on a log scale::

        nm = GeneralizedNelderMead()
        moves = nm.optimize(vertices=[[2.0, 2.0, 0.75],
                                      [2.9, 2.0, 0.87],
                                      [3.5, 2.5, 0.80],
                                      [2.4, 1.5, 0.82]],
                            fitness_values=[1.98, 1.38, 4.76, 2.10],
                            parameter_transforms={0: 'log'})
        moves['reflection']     # the point to evaluate next
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]

    @staticmethod
    def rank(fitness_values):
        """
        Indices of the vertices from best (lowest fitness) to worst.

        Raises:
            ValueError: All fitness values are equal, so there is no best or
                worst vertex and no direction to move in.
        """
        fitness = np.asarray(fitness_values, dtype=float)
        best, worst = int(np.argmin(fitness)), int(np.argmax(fitness))
        if best == worst:
            raise ValueError('All fitness values are equal: the simplex has no worst vertex to replace.')
        between = [int(i) for i in np.argsort(fitness, kind='stable') if i not in (best, worst)]
        return [best] + between + [worst]

    def compute(self, vertices, fitness_values, restricted=False):
        """
        Candidate moves in the space the vertices are given in.

        Returns:
            dict: ``order`` (vertex indices, best to worst), ``centroid`` (of
            all vertices but the worst), ``reflection``, ``expansion`` (absent
            when ``restricted``), ``inner_contraction``, ``outer_contraction``
            and ``shrink`` (the non-best vertices moved towards the best, in
            the order of ``order[1:]``).
        """
        points = np.asarray(vertices, dtype=float)
        if points.ndim != 2 or points.shape[0] != points.shape[1] + 1:
            raise ValueError("A simplex for n parameters needs n + 1 vertices of n values each; "
                             "got an array of shape {}.".format(points.shape))
        if len(fitness_values) != points.shape[0]:
            raise ValueError("Need one fitness value per vertex: got {} for {} vertices.".format(
                len(fitness_values), points.shape[0]))

        alpha, gamma = self.settings["NM_alpha"], self.settings["NM_gamma"]
        beta, delta = self.settings["NM_beta"], self.settings["NM_delta"]

        order = self.rank(fitness_values)
        best, worst = points[order[0]], points[order[-1]]
        centroid = np.mean(points[order[:-1]], axis=0)

        reflection = centroid + alpha * (centroid - worst)
        moves = {'order': order, 'centroid': centroid, 'reflection': reflection}
        if not restricted:
            moves['expansion'] = centroid + gamma * (reflection - centroid)
        moves['inner_contraction'] = centroid + beta * (worst - centroid)
        moves['outer_contraction'] = centroid + beta * (reflection - centroid)
        moves['shrink'] = np.array([best + delta * (points[i] - best) for i in order[1:]])
        return moves

    @staticmethod
    def _transforms(parameter_transforms, dimensions):
        """Normalize ``parameter_transforms`` to a list of (forward, inverse) or None."""
        transforms = [None] * dimensions
        if not parameter_transforms:
            return transforms
        items = (parameter_transforms.items() if isinstance(parameter_transforms, dict)
                 else enumerate(parameter_transforms))
        for index, transform in items:
            if transform is None:
                continue
            if isinstance(transform, str):
                if transform != 'log':
                    raise ValueError("Unknown transform {!r}; use 'log' or a (forward, inverse) pair.".format(transform))
                transform = _LOG
            transforms[index] = tuple(transform)
        return transforms

    def optimize(self, vertices, fitness_values, restricted=False, parameter_transforms=None):
        """
        Candidate moves for the simplex.

        Args:
            vertices (array): Shape (n + 1, n): the parameter values of each vertex.
            fitness_values (array): Fitness of each vertex; lower is better.
            restricted (bool): Leave out the expansion move (restricted Nelder-Mead).
            parameter_transforms (dict or list, optional): Parameters to
                optimize on another scale. Maps a parameter index to ``'log'``
                or to a ``(forward, inverse)`` pair of functions. The moves are
                computed on the transformed scale and returned in the original one.

        Returns:
            dict: The candidate points ``reflection``, ``expansion`` (absent
            when ``restricted``), ``inner_contraction`` and
            ``outer_contraction``, each an array of n parameter values, and
            ``shrink``, an array with the n non-best vertices moved towards the
            best one. ``order`` lists the vertex indices from best to worst.
        """
        points = np.array(vertices, dtype=float)
        if points.ndim != 2:
            raise ValueError("vertices must be a 2D array of shape (n + 1, n).")
        transforms = self._transforms(parameter_transforms, points.shape[1])

        for index, transform in enumerate(transforms):
            if transform is not None:
                points[:, index] = transform[0](points[:, index])

        moves = self.compute(points, fitness_values, restricted=restricted)

        for name, value in moves.items():
            if name == 'order':
                continue
            value = np.array(value, dtype=float)
            for index, transform in enumerate(transforms):
                if transform is not None:
                    value[..., index] = transform[1](value[..., index])
            moves[name] = value
        del moves['centroid']
        return moves


class NelderMead:
    """
    Candidate Nelder-Mead moves for the two cowboe parameters A and V.

    The simplex is a triangle in (ln A, V). A figure of every candidate move
    is written to the current directory.

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.
    """

    # move -> (figure name, marker, label)
    _FIGURES = {
        'reflection': ('reflected', 'g*', 'Reflected'),
        'expansion': ('expanded', 'b*', 'expanded'),
        'inner_contraction': ('inner_c', 'k*', 'inner_c'),
        'outer_contraction': ('outer_c', 'c*', 'outer_c'),
    }

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]
        self.visualizer = Visualizer(self.settings)
        self.generalized = GeneralizedNelderMead(self.settings)

    def optimize(self, a_values, v_values, fitness_values, restricted=False, plot=True):
        """
        Candidate moves for a simplex of three evaluated points.

        Args:
            a_values (list): A values of the 3 points.
            v_values (list): V (energy barrier) values of the 3 points.
            fitness_values (list): Fitness of the 3 points against the
                benchmark; lower is better.
            restricted (bool): Leave out the expansion move.
            plot (bool): Write a figure per candidate move.

        Returns:
            dict: ``[A, V]`` of each candidate, rounded to 4 decimals, under the
            keys ``'reflection'``, ``'expansion'`` (absent when ``restricted``),
            ``'in_contract'``, ``'out_contract'``, ``'shrink_worst'`` and
            ``'shrink_other'``.
        """
        if not (len(a_values) == len(v_values) == len(fitness_values) == 3):
            raise ValueError("NelderMead works on 3 points: give 3 A values, 3 V values and 3 fitness values. "
                             "Use GeneralizedNelderMead for more parameters.")

        points = np.c_[np.log(np.asarray(a_values, dtype=float)), np.asarray(v_values, dtype=float)]
        moves = self.generalized.compute(points, fitness_values, restricted=restricted)

        if plot:
            self._plot_moves(points, fitness_values, moves)

        def convert(point):
            return [round(float(np.exp(point[0])), 4), round(float(point[1]), 4)]

        result = {'reflection': convert(moves['reflection'])}
        if not restricted:
            result['expansion'] = convert(moves['expansion'])
        result['in_contract'] = convert(moves['inner_contraction'])
        result['out_contract'] = convert(moves['outer_contraction'])
        # shrink is ordered second best, then worst
        result['shrink_worst'] = convert(moves['shrink'][1])
        result['shrink_other'] = convert(moves['shrink'][0])

        print('\n')
        print('{}\t\t{}\t{}'.format('Move', 'A', 'V'))
        print('==============================')
        for move, (a, v) in result.items():
            print('{}\t{}\t{}'.format(move, a, v))
        print('==============================')

        return result

    # ---------------------------------------------------------------- figures
    def _plot_simplex(self, points, fitness_values, order, centroid):
        """The triangle with its best, worst and other vertex and the centroid."""
        best, other, worst = order
        closed = np.vstack([points, points[0]])
        plt.plot(points[:, 0], points[:, 1], 'k.', markersize='5')
        plt.plot(closed[:, 0], closed[:, 1], 'k-')
        plt.xlabel('ln A')
        plt.ylabel(r'$\Delta$ U')

        styles = {best: ('best', 'g'), worst: ('worst', 'r'), other: ('other', 'y')}
        for index, (x, y) in enumerate(points):
            role, color = styles[index]
            plt.plot(x, y, color + '^', markersize='10',
                     label='{} ({:.4f},{:.4f})'.format(role, np.exp(x), y))
            plt.annotate('{:.4f}'.format(fitness_values[index]), (x, y), textcoords="offset points",
                         xytext=(0, 5), color=color, ha='center')

        plt.plot(centroid[0], centroid[1], 'b^', markersize='10',
                 label='centroid ({:.4f},{:.4f})'.format(np.exp(centroid[0]), centroid[1]))

    def _finish(self, points, new_points, stem):
        everything = np.vstack([points] + [np.atleast_2d(p) for p in new_points])
        plt.xlim((everything[:, 0].min() - 0.1, everything[:, 0].max() + 0.1))
        plt.ylim((everything[:, 1].min() - 0.1, everything[:, 1].max() + 0.1))
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        self.visualizer.save_figure(self.visualizer.filename(stem))

    def _plot_moves(self, points, fitness_values, moves):
        order, centroid = moves['order'], moves['centroid']
        worst = points[order[-1]]

        for move, (stem, marker, label) in self._FIGURES.items():
            if move not in moves:
                continue
            new = moves[move]
            self._plot_simplex(points, fitness_values, order, centroid)
            plt.plot(new[0], new[1], marker, markersize='10',
                     label='{} ({:.4f},{:.4f})'.format(label, np.exp(new[0]), new[1]))
            plt.plot([new[0], worst[0]], [new[1], worst[1]], 'k--')
            if move == 'inner_contraction':
                plt.plot([new[0], centroid[0]], [new[1], centroid[1]], 'k--')
            self._finish(points, [new], stem)

        shrink_other, shrink_worst = moves['shrink']
        self._plot_simplex(points, fitness_values, order, centroid)
        plt.plot(shrink_worst[0], shrink_worst[1], 'm*', markersize='10',
                 label='s_worst ({:.4f},{:.4f})'.format(np.exp(shrink_worst[0]), shrink_worst[1]))
        plt.plot(shrink_other[0], shrink_other[1], 'k*', markersize='10',
                 label='s_other ({:.4f},{:.4f})'.format(np.exp(shrink_other[0]), shrink_other[1]))
        self._finish(points, [shrink_worst, shrink_other], 'shrink')


def create_progress_file(points, filename='progress.txt'):
    """
    Write the history of simplexes to a progress file.

    Args:
        points (array): Shape (steps, 3, 3): for every step the three vertices
            of the simplex, each as (A, V, fitness).
        filename (str): Name of the file to write.

    Returns:
        str: ``filename``.
    """
    with open(filename, 'w') as progress:
        for simplex in np.asarray(points):
            progress.write('\n# New row/simplex/step\n')
            for vertex in simplex:
                progress.write(str(vertex).strip('[]'))
                progress.write('\n')
    return filename


def _load_progress(progress_file):
    """Progress file as an array of shape (steps, 3, 3)."""
    data = np.loadtxt(progress_file)
    return data.reshape((int(len(data) / 3), 3, 3))


class NMProgressAnalyzer:
    """
    Summary of a two-parameter Nelder-Mead run: a figure per simplex, a gif of
    the steps, and the area and stopping criterion over the steps.

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]

    def analyze_progress(self, progress_file, fps=1):
        """
        Analyze the steps recorded in a progress file.

        Args:
            progress_file (str): File from :func:`create_progress_file`: the
                values A, V and fitness in 3 columns, in groups of 3 rows (the
                three vertices of the simplex at each step).
            fps (int): Frames per second of the gif.

        Returns:
            dict: ``folder`` (where the figures were written), ``gif``,
            ``areas`` and ``stop_values`` (one per step; the stopping criterion
            is the RMSD of the three fitness values) and ``properties`` (per
            step: area, centroid, circumradius, distance from the centroid to
            the best vertex, and flatness).
        """
        points = _load_progress(progress_file)
        folder = FileHandler.ensure_directory(
            'cowboe_NM_steps_{}'.format(datetime.now().strftime("%Y-%m-%d_%H-%M-%S")))

        areas, stop_values, properties = [], [], []
        frames = []
        for index, simplex in enumerate(points):
            plt.cla()
            area, stop = self._plot_simplex(simplex, index, points)
            areas.append(area)
            stop_values.append(stop)
            frame = os.path.join(folder, '{}.jpg'.format(index + 1))
            plt.savefig(frame, dpi=300)
            quiet_show(plt)
            plt.close()
            frames.append(frame)

            props = self._calculate_simplex_properties(simplex)
            properties.append(props)
            print('\n\nThe area of the simplex is:\t\t{}'.format(props['area']))
            print('The flatness of the simplex is:\t\t{}'.format(props['flatness']))
            print('The centroid of the simplex is:\t\t{}'.format(props['centroid']))
            print('The circum circle radius of the simplex is:\t\t{}'.format(props['circumradius']))
            print('The distance between centroid and the best point of the simplex is:\t\t{}\n\n'.format(
                props['centroid_to_best']))

        plt.plot(areas, 'r^--')
        plt.ylim((0, np.max(areas) * 1.10))
        plt.xlabel('simplexes', weight='bold')
        plt.ylabel('area', weight='bold')
        plt.savefig(os.path.join(folder, 'Area of simplexes.pdf'), bbox_inches='tight', dpi=300)
        quiet_show(plt)
        plt.close()

        plt.plot(stop_values, 'bs--')
        plt.ylim((0, np.max(stop_values) * 1.10))
        plt.axhline(y=np.min(stop_values) + 0.1, c='g', ls='-.')
        plt.xlabel('simplexes', weight='bold')
        plt.ylabel('RMSD - stopping criteria', weight='bold')
        plt.savefig(os.path.join(folder, 'RMSF-fit().pdf'), bbox_inches='tight', dpi=300)
        quiet_show(plt)
        plt.close()

        print('\nConstructing GIF image of the NM steps ...')
        gif = self._create_animation(frames, folder, fps)
        print('\nDone ...!')

        return {'folder': folder, 'gif': gif, 'areas': areas, 'stop_values': stop_values,
                'properties': properties}

    @staticmethod
    def _scientific(value):
        """Scientific notation in mathtext, e.g. 1.2345 x 10^-3."""
        mantissa, exponent = ('%1.4e' % value).split('e')
        return r'${} \times 10^{{{}}}$'.format(mantissa, int(exponent))

    @staticmethod
    def _sides(x, y):
        return (math.sqrt((x[0] - x[1]) ** 2 + (y[0] - y[1]) ** 2),
                math.sqrt((x[1] - x[2]) ** 2 + (y[1] - y[2]) ** 2),
                math.sqrt((x[0] - x[2]) ** 2 + (y[0] - y[2]) ** 2))

    def _calculate_area(self, x, y):
        """Area of the triangle with corners (x[i], y[i]), by Heron's formula."""
        a, b, c = self._sides(x, y)
        s = (a + b + c) / 2
        return round((s * (s - a) * (s - b) * (s - c)) ** 0.5, 8)

    @staticmethod
    def _calculate_stopping_criterion(fitness):
        """RMSD of the three fitness values around their mean."""
        return float(np.sqrt((1 / 3.0) * np.sum((np.asarray(fitness) - np.mean(fitness)) ** 2)))

    def _calculate_simplex_properties(self, simplex):
        x, y, fitness = np.log(simplex[:, 0]), np.array(simplex[:, 1]), np.array(simplex[:, 2])
        best = np.argmin(fitness)
        a, b, c = self._sides(x, y)
        area = self._calculate_area(x, y)
        cx, cy = (x[0] + x[1] + x[2]) / 3.0, (y[0] + y[1] + y[2]) / 3.0
        return {
            'area': area,
            'centroid': (round(float(cx), 4), round(float(cy), 4)),
            'circumradius': round(float((a * b * c) / ((a + b + c) * (b + c - a) * (c + a - b) * (a + b - c)) ** 0.5), 6),
            'centroid_to_best': round(float(((x[best] - cx) ** 2 + (y[best] - cy) ** 2) ** 0.5), 6),
            'flatness': round(float(area / (max(a, b, c) ** 3)), 6),
        }

    def _plot_simplex(self, simplex, index, points):
        """Draw one simplex over the outline of the previous one."""
        x, y, fitness = np.log(simplex[:, 0]), np.array(simplex[:, 1]), np.array(simplex[:, 2])

        def outline(px, py, style):
            plt.plot([px[0], px[1], px[2], px[0]], [py[0], py[1], py[2], py[0]], style)

        if index != 0:
            previous = points[index - 1]
            outline(np.log(previous[:, 0]), previous[:, 1], 'k--')

        plt.xlabel('ln A', fontsize=14, weight='bold')
        plt.ylabel(r'$\Delta$ U', fontsize=14, weight='bold')
        outline(x, y, 'k-')
        plt.xticks(fontsize=14, weight='bold')
        plt.yticks(fontsize=14, weight='bold')

        area = self._calculate_area(x, y)
        stop = self._calculate_stopping_criterion(fitness)

        all_x, all_y = np.log(points[:, :, 0].flatten()), points[:, :, 1].flatten()
        plt.xlim(all_x.min() - 0.15, all_x.max() + 0.15)
        plt.ylim(all_y.min() - 0.15, all_y.max() + 0.15)

        best, worst = np.argmin(fitness), np.argmax(fitness)
        for vertex in range(3):
            marker = 'g^' if vertex == best else 'rX' if vertex == worst else 'yo'
            plt.plot(x[vertex], y[vertex], marker, markersize=15, label='{:.4f}'.format(fitness[vertex]))

        plt.annotate('area = {}'.format(self._scientific(area)), (all_x.max() - 0.35, all_y.max() + 0.1),
                     textcoords="axes fraction", xytext=(0.5, 0.93), ha='center',
                     bbox=dict(boxstyle='round,pad=0.2', fc='red', alpha=0.3), size=14)
        plt.annotate('{}'.format(index + 1), xy=(1.35, 0.95), textcoords="axes fraction",
                     xytext=(0.96, 0.9), color='k', fontsize=18, ha='center',
                     bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.3))
        plt.legend(loc='lower right')
        return area, stop

    @staticmethod
    def _create_animation(frames, folder, fps=1):
        """Assemble the per-step figures into a gif."""
        images = []
        for frame in frames:
            with Image.open(frame) as image:
                images.append(image.convert('RGB'))
        gif = os.path.join(folder, 'cowboe_NM_steps_FPS_{}.gif'.format(fps))
        images[0].save(gif, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0)
        return gif


class SurfacePlotter:
    """
    Rotating 3D surface of the fitness over (ln A, V).

    Args:
        settings (dict, optional): Settings to use instead of ``SETTINGS['common']``.
    """

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else SETTINGS["common"]

    def create_surface_plot(self, progress_file, fps=15, dpi=300, name='cowboe3Dsurface.mp4'):
        """
        Constructs a 3D surface plot of the evaluated parameter combinations
        and saves it as an mp4. ffmpeg must be installed in the system path.

        Args:
            progress_file (str): File from :func:`create_progress_file`.
            fps (int): Frames per second of the animation.
            dpi (int): Dots per inch of the animation.
            name (str): File name of the animation.

        Returns:
            str: ``name``.

        Raises:
            RuntimeError: ffmpeg is not available.
        """
        if not animation.writers.is_available('ffmpeg'):
            raise RuntimeError("The 3D surface animation needs ffmpeg, but it was not found in the "
                               "system path. See https://www.ffmpeg.org/download.html")
        writer = animation.writers['ffmpeg'](fps=fps, metadata=dict(artist='Me'), bitrate=1800)

        points = _load_progress(progress_file)
        x = np.log(points[:, :, 0].flatten())
        y = points[:, :, 1].flatten()
        z = points[:, :, 2].flatten()

        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        surface = ax.plot_trisurf(x, y, z, linewidth=0.2, antialiased=False, cmap=cm.plasma, edgecolor='none')
        fig.colorbar(surface)
        ax.set_zlim(min(z) - 0.25, max(z) + 0.25)

        def rotate(angle):
            ax.view_init(azim=angle)

        print('\n constructing 3D surface plot for the points and fit() values')
        rotation = animation.FuncAnimation(fig, rotate, frames=np.arange(0, 360, 1), interval=50)
        rotation.save(name, writer=writer, dpi=dpi)
        plt.close(fig)
        return name
