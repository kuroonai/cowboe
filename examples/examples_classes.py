#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Walkthrough of the cowboe workflow with the class-based interface (cowboe 1.2
and later), using the data in this folder. examples.py does the same with the
function names of earlier versions; both give the same results.

Run it from anywhere with

    python examples_classes.py

The steps that need external programs (wham and ffmpeg) are skipped with a
message when the program is not installed; the PMF files wham would produce
(benchmark.txt and 3.txt) are already present in this folder.
"""

import os
import shutil

import matplotlib
# Figures are written to disk. Comment the next line out to also see them on screen.
matplotlib.use('Agg')
from matplotlib import animation

import numpy as np

from cowboe import (pmf_to_points, cowboe, cowboe_wham, WindowCalculator, ComparisonAnalyzer,
                    PMFPlotter, NelderMead, GeneralizedNelderMead, NMProgressAnalyzer,
                    SurfacePlotter, create_progress_file, KSAnalyzer, OverlapAnalyzer,
                    TrajectoryProcessor, update_settings)

# All files are read from and written to the folder holding this script.
loc = os.path.dirname(os.path.abspath(__file__))
os.chdir(loc)

###############################################################################
# 0. Settings
###############################################################################
# The defaults describe the system studied in the paper (24 conventional
# windows of width 0.5 between 2.5 and 14.5 angstrom). Update them for your own
# system before anything else. update_settings rejects names it does not know.
update_settings('common', {'param_B': 2.0})

# Axis limits of the PMF plots. With None (the default) matplotlib picks them.
update_settings('common', {'xlim': (2, 16), 'ylim': (-0.5, 16)})

###############################################################################
# 1. Window construction
###############################################################################
# Test pmf -> gradient on a fine grid. Also saved as variables.pkl for cowboe().
points = pmf_to_points(location=loc, test_pmf='test_pmf.txt', order=12)

# WindowCalculator is the method on its own: no files, no figures. Here it
# shows how the number of windows responds to A.
calculator = WindowCalculator()
print('\n   A    windows   largest K')
for a in (2.0, 2.9, 3.5):
    scan = calculator.build(points['x'], points['y'], points['extremes'],
                            param_a=a, param_v=0.8, sampling_considered=8)
    print('%5.2f %8d %11.2f' % (a, scan['count'], scan['force_constants'].max()))

# cowboe() runs the same calculation for one combination and writes the window
# table, a log and the diagnostic figures to the folder 'point3'.
# sampling_considered is the sampling in ns per window of the conventional scheme.
result = cowboe(param_a=3.5, param_v=0.8, sampling_considered=8, name='point3', location=loc)
print('\n{} windows written to {}'.format(result['count'], result['file']))

###############################################################################
# 2. PMF from the trajectories (needs wham)
###############################################################################
if shutil.which('wham'):
    for run in ('benchmark', '3'):
        cowboe_wham(location=os.path.join(loc, run), name=run + '.txt', mc_trials=0,
                    hist_min=2.0, hist_max=14.5, num_bins=100, tol=0.0001, temp=298,
                    numpad=0, metadatafile='list.txt')
else:
    print('\nwham not found in the system path: using the PMF files shipped with the examples.')

###############################################################################
# 3. Plotting and comparing PMFs
###############################################################################
PMFPlotter().plot_pmf('benchmark.txt', name='benchmark')

analyzer = ComparisonAnalyzer()
analyzer.plot_difference('benchmark.txt', '3.txt', name='benchmark-3-diff')
analyzer.compare_pmfs(['benchmark.txt', '3.txt'], name='comparison_benchmark_3', splices=[8, 10])

# Fitness of the test case with respect to the benchmark.
fitness = analyzer.calculate_pmf_difference('3.txt', 'benchmark.txt', from_min=False)
print('fitness (maximum deviation):', fitness['absolute maximum deviation'])

###############################################################################
# 4. Nelder-Mead steps
###############################################################################
# Three evaluated (A, V) combinations form the simplex. optimize() returns the
# possible moves; the user evaluates the chosen one (see the documentation).
nm = NelderMead()
moves = nm.optimize(a_values=[2.0, 2.9, 3.5], v_values=[0.75, 0.87, 0.80],
                    fitness_values=[1.9834, 1.3844, 4.7587])
restricted = nm.optimize([2.0, 2.9, 3.5], [0.75, 0.87, 0.80], [1.9834, 1.3844, 4.7587],
                         restricted=True, plot=False)

# The same for any number of parameters, here A, B and V with A on a log scale.
# The fitness values are made up for the illustration.
moves_3d = GeneralizedNelderMead().optimize(
    vertices=[[2.0, 2.0, 0.75], [2.9, 2.0, 0.87], [3.5, 2.5, 0.80], [2.4, 1.5, 0.82]],
    fitness_values=[1.98, 1.38, 4.76, 2.10],
    parameter_transforms={0: 'log'})
print('\nnext (A, B, V) to evaluate:', np.round(moves_3d['reflection'], 4))

# History of the simplexes: steps x 3 vertices x (A, V, fitness)
history = np.array([[[2.    , 0.75  , 1.9943], [2.9   , 0.87  , 1.8232], [3.5   , 0.8   , 4.7636]],
                    [[2.    , 0.75  , 1.9943], [2.9   , 0.87  , 1.8232], [1.6571, 0.82  , 0.9899]],
                    [[2.4028, 0.94  , 2.0045], [2.9   , 0.87  , 1.8232], [1.6571, 0.82  , 0.9899]],
                    [[2.0939, 0.7975, 1.4695], [2.9   , 0.87  , 1.8232], [1.6571, 0.82  , 0.9899]],
                    [[2.0939, 0.7975, 1.4695], [1.1965, 0.7475, 3.5148], [1.6571, 0.82  , 0.9899]],
                    [[2.0939, 0.7975, 1.4695], [2.3242, 0.8394, 1.8202], [1.6571, 0.82  , 0.9899]]])
create_progress_file(history)

summary = NMProgressAnalyzer().analyze_progress('progress.txt')
print('stopping criterion per step:', np.round(summary['stop_values'], 4))

if animation.writers.is_available('ffmpeg'):
    SurfacePlotter().create_surface_plot('progress.txt')
else:
    print('\nffmpeg not found in the system path: skipping the 3D surface animation.')

###############################################################################
# 5. Trajectory and sampling checks
###############################################################################
point = os.path.join(loc, '3')

# New trajectory files holding the first 50 % of the sampling.
folder = TrajectoryProcessor.slice_trajectories(point, name='3', percentage=50.0, listfile='list.txt')

# Kolmogorov-Smirnov test of each window's full trajectory against its first 85 %.
ks = KSAnalyzer().analyze_distributions(point, 'list.txt', percentage=85)
print('smallest p-value:', min(ks['p_values']))

# Coefficient of overlap between the distributions of neighbouring windows.
overlap = OverlapAnalyzer().calculate_overlap(point, name='3', listfile='list.txt')
print('overlap of neighbouring windows:', np.round(np.diag(overlap, 1), 3))
