Reference
=========

Everything is imported from the top level of the package:

.. code-block:: python

   from cowboe import pmf_to_points, cowboe, WindowCalculator, NelderMead

.. currentmodule:: cowboe

Window construction
-------------------

.. autofunction:: pmf_to_points
.. autofunction:: cowboe

.. autoclass:: WindowCalculator
   :members:

PMF and fitness
---------------

.. autofunction:: cowboe_wham

.. autoclass:: ComparisonAnalyzer
   :members:

.. autoclass:: PMFPlotter
   :members:

Nelder-Mead optimization
------------------------

.. autoclass:: NelderMead
   :members:

.. autoclass:: GeneralizedNelderMead
   :members:

.. autofunction:: create_progress_file

.. autoclass:: NMProgressAnalyzer
   :members:

.. autoclass:: SurfacePlotter
   :members:

Trajectory and sampling checks
------------------------------

.. autoclass:: KSAnalyzer
   :members:

.. autoclass:: OverlapAnalyzer
   :members:

.. autoclass:: TrajectoryProcessor
   :members:

Settings
--------

.. autofunction:: update_settings
.. autofunction:: settings_update

``SETTINGS`` is the dictionary holding the defaults. See :doc:`settings`.

Helpers
-------

.. autoclass:: Visualizer
   :members:

.. autoclass:: FileHandler
   :members:

.. _legacy-functions:

Function names before 1.2
-------------------------

These call the classes above and remain available, so existing scripts keep
running. They take keyword arguments only.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Function
     - Now
   * - ``pmftopoints``
     - :func:`pmf_to_points`
   * - ``cowboefit``
     - :meth:`ComparisonAnalyzer.calculate_pmf_difference`
   * - ``pmfcompare``
     - :meth:`ComparisonAnalyzer.compare_pmfs`
   * - ``pmfdiff``
     - :meth:`ComparisonAnalyzer.plot_difference`
   * - ``cowboe_pmfplot``
     - :meth:`PMFPlotter.plot_pmf`
   * - ``cowboeNM``, ``cowboeRNM``
     - :meth:`NelderMead.optimize`
   * - ``progressfile``
     - :func:`create_progress_file`
   * - ``NMprogress``
     - :meth:`NMProgressAnalyzer.analyze_progress`
   * - ``cowboe3Dsurface``
     - :meth:`SurfacePlotter.create_surface_plot`
   * - ``cowboeKS``
     - :meth:`KSAnalyzer.analyze_distributions`
   * - ``cowboe_OVL``
     - :meth:`OverlapAnalyzer.calculate_overlap`
   * - ``cowboe_trajcut``
     - :meth:`TrajectoryProcessor.slice_trajectories`

:func:`cowboe` and :func:`cowboe_wham` kept their names and accept their old
argument names (``A``, ``B``, ``V``, ``sc``, ``rcstart``, ``rcstop``,
``MCtrials``) alongside the new ones.

.. autofunction:: pmftopoints
.. autofunction:: cowboefit
.. autofunction:: pmfcompare
.. autofunction:: pmfdiff
.. autofunction:: cowboe_pmfplot
.. autofunction:: cowboeNM
.. autofunction:: cowboeRNM
.. autofunction:: progressfile
.. autofunction:: NMprogress
.. autofunction:: cowboe3Dsurface
.. autofunction:: cowboeKS
.. autofunction:: cowboe_OVL
.. autofunction:: cowboe_trajcut
