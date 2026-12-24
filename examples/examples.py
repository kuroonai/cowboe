#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 23 14:44:35 2021

@author:Naveen Kumar Vasudevan, 
        Doctoral Candidate, 
        The Xi Research Group, 
        Department of Chemical Engineering,
        McMaster University, 
        Hamilton, 
        Canada.
        
        naveenovan@gmail.com
        https://naveenovan.wixsite.com/kuroonai
        
        Dr. Li Xi,
        Assistant Professor
        Department of Chemical Engineering,
        McMaster University, 
        Hamilton, 
        Canada.
        
        xili@mcmaster.ca
        http://xiresearch.org/   

Walkthrough of the cowboe workflow using the data in this folder.

Run it from anywhere with

    python examples.py

Steps 2 and 7 need external programs (wham and ffmpeg). They are skipped with
a message when the program is not installed; the PMF files they would produce
(benchmark.txt and 3.txt) are already present in this folder.
"""

import os
import shutil

import matplotlib
# Figures are written to disk. Comment the next line out to also see them on screen.
matplotlib.use('Agg')
from matplotlib import animation

import numpy as np

from cowboe import pmftopoints, cowboe, cowboefit, settings_update
from cowboe import cowboeKS, cowboeRNM, cowboeNM, progressfile, NMprogress, cowboe3Dsurface
from cowboe import cowboe_wham, pmfcompare, cowboe_settings, wham_settings
from cowboe import cowboe_trajcut, cowboe_OVL, cowboe_pmfplot, pmfdiff

# All files are read from and written to the folder holding this script.
loc = os.path.dirname(os.path.abspath(__file__))
os.chdir(loc)

###############################################################################
# 0. Settings
###############################################################################
'''
cowboe_settings and wham_settings hold the defaults. They describe the system
studied in the paper (24 conventional windows of width 0.5 between 2.5 and
14.5 angstrom), so update them for your own system before anything else.
settings_update() prints every setting.
'''
cowboe_settings.update({"param B" : 2.0})

# Axis limits of the PMF plots. With None (the default) matplotlib picks them.
cowboe_settings.update({"xlim" : (2, 16), "ylim" : (-0.5, 16)})

# To update the wham_setting dictionary. This can be used to change the default values.
wham_settings.update({"tol" : 0.00015})

###############################################################################
# 1. Window construction
###############################################################################
'''
pmftopoints() converts the test pmf into the gradient the algorithm works on.
It writes a pickle file called variables.pkl to 'location', which cowboe() reads.
'''
pmftopoints(location=loc, testpmf='test_pmf.txt', order=12)

'''
cowboe() iteratively constructs the windows for the given parameters and writes
the sampling time and force constant of each window to the folder 'name'.

sc is the sampling considered in ns per window of the conventional scheme: 8
means 8 ns/window for the conventional number of windows. Together with the
'conventional ...' settings it gives the total computation the conventional
routine would have used, which is redistributed over the new windows.
'''
cowboe(A=3.5000, B=2.0, V=0.8000, sc=8, name='point3', subtype='100mc',
       location=loc, equal_sampling=True)

###############################################################################
# 2. PMF from the trajectories (needs wham)
###############################################################################
'''
Grossfield, Alan, "WHAM: the weighted histogram analysis method",
version 2.0.10, http://membrane.urmc.rochester.edu/wordpress/?page_id=126

All trajectory files must have a '.traj' extension. list.txt is the metadata
file described in the wham documentation and lists them in window order.
'''
if shutil.which('wham'):
    cowboe_wham(name='benchmark.txt', location=os.path.join(loc, 'benchmark'),
                MCtrials=0, hist_min=2.0, hist_max=14.5, num_bins=100, tol=0.0001,
                temp=298, numpad=0, metadatafile='list.txt')

    cowboe_wham(name='3.txt', location=os.path.join(loc, '3'),
                MCtrials=0, hist_min=2.0, hist_max=14.5, num_bins=100, tol=0.0001,
                temp=298, numpad=0, metadatafile='list.txt')
else:
    print('\nwham not found in the system path: using the PMF files shipped with the examples.')

###############################################################################
# 3. Plotting and comparing PMFs
###############################################################################
cowboe_pmfplot(pmf='benchmark.txt', name='benchmark', splice=0)
cowboe_pmfplot(pmf='3.txt', name='3', splice=0)

# To plot two PMF curves and their absolute difference.
pmfdiff(pmf1='benchmark.txt', pmf2='3.txt', name='benchmark-3-diff')

# To compare multiple PMF curves by plotting them together.
pmfcompare(pmfs=['benchmark.txt', '3.txt'], name='comparison_benchmark_3',
           splices=[8, 10], lloc='outside', markzero=False)

# To calculate the fitness of a test case w.r.t. the benchmark case.
fitness = cowboefit(test='3.txt', bench='benchmark.txt', frommin=False)

###############################################################################
# 4. Nelder-Mead steps
###############################################################################
'''
Three evaluated parameter combinations form the initial simplex. cowboeNM and
cowboeRNM return the possible moves for a simplex, and the user selects one
following the Nelder-Mead rules (see the README). The restricted variant (RNM)
does not include the expansion step after reflection.
'''
# A, V and fit() values (here the maximum deviation) for the three points
A = [2.0, 2.9, 3.5]
V = [0.75, 0.8700, 0.8000]
fit = [1.9834, 1.3844, 4.7587]

cowboeNM(A=A, V=V, fit=fit)
cowboeRNM(A=A, V=V, fit=fit)

'''
After a series of (R)NM steps there is a set of subsequent simplexes, each a
3*3 array of (A, V, fit). Six steps give a 6*3*3 array.
'''
p = np.array(   [[[2.    , 0.75  , 1.9943],
                  [2.9   , 0.87  , 1.8232],
                  [3.5   , 0.8   , 4.7636]],

                 [[2.    , 0.75  , 1.9943],
                  [2.9   , 0.87  , 1.8232],
                  [1.6571, 0.82  , 0.9899]],

                 [[2.4028, 0.94  , 2.0045],
                  [2.9   , 0.87  , 1.8232],
                  [1.6571, 0.82  , 0.9899]],

                 [[2.0939, 0.7975, 1.4695],
                  [2.9   , 0.87  , 1.8232],
                  [1.6571, 0.82  , 0.9899]],

                 [[2.0939, 0.7975, 1.4695],
                  [1.1965, 0.7475, 3.5148],
                  [1.6571, 0.82  , 0.9899]],

                 [[2.0939, 0.7975, 1.4695],
                  [2.3242, 0.8394, 1.8202],
                  [1.6571, 0.82  , 0.9899]]])

# Writes progress.txt, which summarizes the steps.
progressfile(points=p)

# Plots the different NM steps and summarizes them as a gif.
NMprogress(progressfile='progress.txt')

'''
3D surface of the parameter space from the evaluated points, saved as mp4.
ffmpeg must be installed in the path:

https://www.ffmpeg.org/download.html
https://anaconda.org/conda-forge/ffmpeg
'''
if animation.writers.is_available('ffmpeg'):
    cowboe3Dsurface(progressfile='progress.txt')
else:
    print('\nffmpeg not found in the system path: skipping cowboe3Dsurface.')

###############################################################################
# 5. Trajectory and sampling checks
###############################################################################
point = os.path.join(loc, '3')

# New trajectory files holding the first 50 % of the sampling.
cowboe_trajcut(percentage=50.0, location=point, name='3', listfile='list.txt', start=0)

'''
Kolmogorov-Smirnov statistic on 2 samples: each window's full trajectory and
its first 85 %. The null hypothesis is that both were drawn from the same
distribution; a large p-value or a small KS statistic means it cannot be rejected.
'''
cowboeKS(location=point, listfile='list.txt', percentage=85)

# Coefficient of overlap (OVL) between the distributions of neighbouring windows.
cowboe_OVL(location=point, listfile='list.txt', name='3', distplot=False)

# Details on the default settings and ways to modify them.
settings_update()
