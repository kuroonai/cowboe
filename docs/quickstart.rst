Quick start
===========

The `examples <https://github.com/kuroonai/cowboe/tree/master/examples>`_
folder of the repository contains a test PMF, a benchmark PMF, and the
trajectories of two umbrella sampling runs: ``benchmark``, the conventional
24-window scheme, and ``3``, a 14-window COWBOE scheme.

``examples/examples.py`` runs the whole workflow on that data:

.. code-block:: sh

   git clone https://github.com/kuroonai/cowboe.git
   cd cowboe
   python examples/examples.py

The same steps, condensed:

.. code-block:: python

   import os
   import shutil
   import numpy as np
   import matplotlib
   matplotlib.use('Agg')   # write figures to disk without opening windows

   from cowboe import (pmftopoints, cowboe, cowboe_wham, cowboefit, pmfcompare, pmfdiff,
                       cowboe_pmfplot, cowboeNM, cowboeRNM, progressfile, NMprogress,
                       cowboe3Dsurface, cowboeKS, cowboe_OVL, cowboe_trajcut,
                       cowboe_settings, wham_settings, settings_update)

   ex = os.path.abspath('examples')   # run from the repository root
   os.chdir(ex)                       # output is written to the current directory

   # 1. Test PMF -> gradient -> variables.pkl (written to `location`)
   pmftopoints(location=ex, testpmf='test_pmf.txt', order=12)

   # 2. Build windows for one parameter combination.
   #    sc is the sampling per window (ns) of the conventional scheme; it sets the
   #    total simulation budget that is redistributed over the new windows.
   cowboe(A=3.5, B=2.0, V=0.8, sc=8, name='point3', subtype='100mc',
          location=ex, equal_sampling=True)
   # -> point3/A=3.5_B=2.0_V=0.8.txt lists left, middle, right, force constant and
   #    sampling time for each of the 14 windows.

   # 3. After running the simulations: PMF from trajectories (requires wham).
   #    benchmark.txt and 3.txt are already in the examples folder.
   if shutil.which('wham'):
       for run in ('benchmark', '3'):
           cowboe_wham(name=run + '.txt', location=os.path.join(ex, run),
                       MCtrials=0, hist_min=2.0, hist_max=14.5, num_bins=100,
                       tol=0.0001, temp=298, numpad=0, metadatafile='list.txt')

   # 4. Plot and score against the benchmark.
   cowboe_pmfplot(pmf='benchmark.txt', name='benchmark')
   pmfdiff(pmf1='benchmark.txt', pmf2='3.txt', name='benchmark_minus_3')
   pmfcompare(pmfs=['benchmark.txt', '3.txt'], name='benchmark_vs_3',
              splices=[8, 10], lloc='outside', markzero=False)
   result = cowboefit(test='3.txt', bench='benchmark.txt', frommin=False)
   # result['absolute maximum deviation'] -> 4.7587 (kcal/mol)

   # 5. Candidate Nelder-Mead moves for a simplex of three evaluated points.
   A   = [2.0, 2.9, 3.5]
   V   = [0.75, 0.87, 0.80]
   fit = [1.9834, 1.3844, 4.7587]
   moves = cowboeNM(A=A, V=V, fit=fit)     # includes the expansion move
   moves = cowboeRNM(A=A, V=V, fit=fit)    # restricted: no expansion
   # -> {'reflection': [1.6571, 0.82], 'in_contract': [2.9033, 0.805], ...}

   # 6. Record and visualize the simplex history (n x 3 x 3: A, V, fitness).
   history = np.array([[[2.0,    0.75,   1.9943],
                        [2.9,    0.87,   1.8232],
                        [3.5,    0.80,   4.7636]],
                       [[2.0,    0.75,   1.9943],
                        [2.9,    0.87,   1.8232],
                        [1.6571, 0.82,   0.9899]]])
   progressfile(points=history)                      # writes progress.txt
   NMprogress(progressfile='progress.txt')           # per-step figures and a gif
   if shutil.which('ffmpeg'):
       cowboe3Dsurface(progressfile='progress.txt')  # mp4, requires ffmpeg

   # 7. Sampling diagnostics on a set of trajectories.
   traj = os.path.join(ex, '3')
   cowboeKS(location=traj, listfile='list.txt', percentage=85)
   cowboe_OVL(location=traj, listfile='list.txt', name='3', distplot=False)
   cowboe_trajcut(location=traj, listfile='list.txt', name='3',
                  percentage=50.0, start=0)

   # Print the current defaults and how to change them.
   settings_update()

What you get
------------

Step 2 writes the window definitions that you feed to your MD setup. For the
example this is 14 windows instead of the conventional 24:

.. code-block:: text

   # Total number of windows = 14
   #  left      middle    right     force constant  sampling time (ns)
      2.5000    2.7722    3.0443    21.6021         12.6593
      3.0443    3.2106    3.3769    57.8562         12.6593
      3.3769    3.6485    3.9200    21.6960         12.6593
      ...
     13.3324   13.9162   14.5000     4.6947         12.6593

Step 4 compares the PMF of that run with the benchmark:

.. figure:: _static/pmf_compare.jpg
   :width: 80%
   :align: center
   :alt: PMF of example run 3 plotted against the benchmark PMF

Step 6 records how the simplex moves through parameter space:

.. figure:: _static/nm_steps.gif
   :width: 70%
   :align: center
   :alt: Animation of successive Nelder-Mead simplexes
