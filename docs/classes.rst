Using the classes
=================

Since version 1.2 the work is done by a set of classes. The functions of
earlier versions call the same classes, so both styles give the same result
and can be mixed. Use the classes when you want the results back as values,
your own settings per object, or more than two parameters to optimize.

Window construction
-------------------

:class:`~cowboe.WindowCalculator` is the numerical method on its own. It
writes no files and draws no figures, which makes it suited to scanning
parameters:

.. code-block:: python

   from cowboe import pmf_to_points, WindowCalculator

   points = pmf_to_points(location='examples', test_pmf='test_pmf.txt')
   calculator = WindowCalculator()

   for a in (2.0, 2.9, 3.5):
       result = calculator.build(points['x'], points['y'], points['extremes'],
                                 param_a=a, param_v=0.8, sampling_considered=8)
       print(a, result['count'], result['force_constants'].max())

``result`` holds ``left``, ``middle``, ``right``, ``force_constants`` and
``sampling_times``, one entry per window, and the same five columns as
``result['table']``.

:func:`~cowboe.cowboe` runs the same calculation and also writes the table,
the log and the figures:

.. code-block:: python

   from cowboe import cowboe

   result = cowboe(param_a=3.5, param_v=0.8, sampling_considered=8,
                   name='point3', location='examples')
   result['file']     # point3/A=3.5_B=2.0_V=0.8.txt

Fitness and plots
-----------------

.. code-block:: python

   from cowboe import ComparisonAnalyzer, PMFPlotter

   analyzer = ComparisonAnalyzer()
   fitness = analyzer.calculate_pmf_difference('3.txt', 'benchmark.txt', from_min=False)
   fitness['absolute maximum deviation']       # 4.7587

   analyzer.compare_pmfs(['benchmark.txt', '3.txt'], name='compare', splices=[8, 10])
   analyzer.plot_difference('benchmark.txt', '3.txt', name='difference')
   PMFPlotter().plot_pmf('benchmark.txt', name='benchmark')

Nelder-Mead in two parameters
-----------------------------

.. code-block:: python

   from cowboe import NelderMead, NMProgressAnalyzer, create_progress_file

   nm = NelderMead()
   moves = nm.optimize(a_values=[2.0, 2.9, 3.5],
                       v_values=[0.75, 0.87, 0.80],
                       fitness_values=[1.9834, 1.3844, 4.7587])
   moves = nm.optimize([2.0, 2.9, 3.5], [0.75, 0.87, 0.80], [1.9834, 1.3844, 4.7587],
                       restricted=True, plot=False)

   create_progress_file(history)                          # history: steps x 3 x 3
   summary = NMProgressAnalyzer().analyze_progress('progress.txt')
   summary['stop_values']                                 # stopping criterion per step

See :doc:`nelder_mead` for how to choose among the moves.

Nelder-Mead in more parameters
------------------------------

:class:`~cowboe.GeneralizedNelderMead` handles any number of parameters, for
example optimizing ``B`` together with ``A`` and ``V``. A simplex for n
parameters has n + 1 vertices.

.. code-block:: python

   from cowboe import GeneralizedNelderMead

   #            A    B    V
   vertices = [[2.0, 2.0, 0.75],
               [2.9, 2.0, 0.87],
               [3.5, 2.5, 0.80],
               [2.4, 1.5, 0.82]]
   fitness  =  [1.98, 1.38, 4.76, 2.10]

   moves = GeneralizedNelderMead().optimize(vertices, fitness,
                                            parameter_transforms={0: 'log'})
   moves['reflection']          # [A, B, V] to evaluate next
   moves['order']               # vertex indices, best to worst

``parameter_transforms`` names the parameters to optimize on another scale:
``'log'``, or a ``(forward, inverse)`` pair of functions. Without it every
parameter is used as given. The result has ``reflection``, ``expansion``
(unless ``restricted=True``), ``inner_contraction``, ``outer_contraction`` and
``shrink``, the n non-best vertices moved towards the best one. No figures are
drawn for more than two parameters.

Trajectory checks
-----------------

.. code-block:: python

   from cowboe import KSAnalyzer, OverlapAnalyzer, TrajectoryProcessor

   ks = KSAnalyzer().analyze_distributions('examples/3', 'list.txt', percentage=85)
   ks['p_values'], ks['ks_statistics'], ks['critical_value']

   overlap = OverlapAnalyzer().calculate_overlap('examples/3', name='3', listfile='list.txt')
   overlap[0, 1]                # overlap coefficient of windows 0 and 1

   folder = TrajectoryProcessor.slice_trajectories('examples/3', name='3',
                                                   percentage=50.0, listfile='list.txt')

Settings per object
-------------------

Every class takes an optional ``settings`` dictionary in place of the shared
defaults:

.. code-block:: python

   from cowboe import SETTINGS, WindowCalculator, ComparisonAnalyzer

   mine = dict(SETTINGS['common'], conv_min_first_window=1.0, xlim=(0, 20))
   WindowCalculator(mine)
   ComparisonAnalyzer(mine)

See :doc:`settings`.
