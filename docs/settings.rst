Settings
========

Defaults live in two dictionaries, ``cowboe_settings`` and ``wham_settings``.
They are ordinary Python dicts: change them with ``update`` before calling
the functions that use them, and the change lasts for the rest of the session.

.. code-block:: python

   from cowboe import cowboe_settings, wham_settings, settings_update

   cowboe_settings.update({'param B': 2.5})
   wham_settings.update({'temp': 298.0})

   settings_update()   # prints every setting and its current value

.. _axis-limits:

Axis limits: xlim and ylim
--------------------------

``xlim`` and ``ylim`` set the axis range of the PMF and gradient figures.
Each one is either ``None`` or a ``(min, max)`` pair, in the units of the
plotted quantity (by default Å for x and kcal/mol for y).

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Value
     - Effect
   * - ``None`` (default)
     - matplotlib chooses the range from the data.
   * - ``(min, max)``
     - The axis is fixed to that range. For ``ylim``, ticks are also placed
       every 2 units starting at ``int(min)``.

Fix both axes
~~~~~~~~~~~~~

.. code-block:: python

   from cowboe import cowboe_settings

   cowboe_settings.update({'xlim': (2, 16), 'ylim': (-0.5, 16)})

These are the values used for the figures in the paper.

Fix one axis only
~~~~~~~~~~~~~~~~~

.. code-block:: python

   cowboe_settings.update({'xlim': (0, 20)})   # y stays automatic

Go back to automatic
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   cowboe_settings.update({'xlim': None, 'ylim': None})

Different limits for different figures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same two settings are shared by every figure, and a PMF and its gradient
usually need different y ranges. Change the setting between calls:

.. code-block:: python

   # gradient figures: |dF/dξ| up to about 12 kcal/mol/Å
   cowboe_settings.update({'xlim': (2, 16), 'ylim': (0, 12)})
   pmftopoints(location='.', testpmf='test_pmf.txt')
   cowboe(A=3.5, V=0.8, sc=8, name='point3', subtype='run', location='.')

   # PMF figures: free energy up to about 20 kcal/mol
   cowboe_settings.update({'ylim': (-0.5, 20)})
   pmfcompare(pmfs=['benchmark.txt', '3.txt'], name='compare', splices=[8, 10])

Which figures use them
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Figures affected
   * - :func:`~cowboe.pmftopoints`
     - PMF and fit, gradient and fit, initial guess
   * - :func:`~cowboe.cowboe`
     - Initial guess, window distribution; ``xlim`` only for the harmonic
       potentials
   * - :func:`~cowboe.pmfcompare`
     - The comparison figure

``cowboe_pmfplot``, ``pmfdiff``, ``cowboefit`` and the Nelder-Mead and
trajectory figures always scale automatically.

.. note::

   ``xlim`` and ``ylim`` only change how figures are drawn. They have no
   effect on the windows, force constants or fitness values. The range of
   the reaction coordinate that the windows cover is set by
   ``conv. min of 1st window`` and ``conv. min of last window`` below.

Describing your system
----------------------

The conventional-scheme defaults describe the system studied in the paper:
24 windows of width 0.5 between 2.5 and 14.5 Å. They fix the outer edges of
the generated windows and the sampling budget, so set them for your own
system. :func:`~cowboe.pmftopoints` warns when the test PMF does not span the
configured range.

.. code-block:: python

   cowboe_settings.update({'conv. min of 1st window': 1.0,
                           'conv. min of last window': 20.0,
                           'conventional window width': 0.5,
                           'conventional no of windows': 39})

All cowboe_settings
-------------------

.. list-table::
   :header-rows: 1
   :widths: 32 18 50

   * - Key
     - Default
     - Meaning
   * - ``conv. min of 1st window``
     - ``2.5``
     - Centre of the first conventional window. Sets the lower edge of the
       generated windows and the default start of the range.
   * - ``conv. min of last window``
     - ``14.5``
     - Centre of the last conventional window. Sets the upper edge of the
       generated windows and the default end of the range.
   * - ``conventional window width``
     - ``0.5``
     - Spacing of the conventional windows. Sets the conventional force
       constant used for comparison.
   * - ``conventional no of windows``
     - ``24``
     - Number of conventional windows. With ``sc``, sets the total sampling
       budget.
   * - ``conventional force constant``
     - ``7``
     - Force constant of the conventional scheme (informational).
   * - ``param B``
     - ``2.0``
     - Default maximum window width.
   * - ``equal_sampling``
     - ``True``
     - Give every window the same sampling time. ``False`` distributes it in
       proportion to window width.
   * - ``polynomial fit order``
     - ``12``
     - Order of the polynomial fitted to the test PMF.
   * - ``Number of datapoints``
     - ``100000``
     - Points on the grid the gradient is interpolated onto.
   * - ``xlim``, ``ylim``
     - ``None``
     - Axis limits of the PMF and gradient figures. See :ref:`axis-limits`.
   * - ``reaction coordinate unit``
     - ξ in Å
     - Label of the x axis.
   * - ``PMF unit``
     - kcal/mol
     - Label of the y axis of PMF figures.
   * - ``fig extension``
     - ``jpg``
     - Format of saved figures, for example ``png`` or ``pdf``.
   * - ``error bar``
     - ``False``
     - Draw error bars from the third column of PMF files.
   * - ``error every``
     - ``3``
     - Draw an error bar on every n-th point.
   * - ``markers``, ``colors``, ``linestyles``
     - lists
     - Styles cycled through by ``pmfcompare``.
   * - ``mark every``, ``marker size``
     - ``3``, ``10``
     - Marker spacing and size.
   * - ``NM_alpha``, ``NM_gamma``, ``NM_beta``, ``NM_delta``
     - ``1``, ``2``, ``0.5``, ``0.5``
     - Reflection, expansion, contraction and shrink coefficients.
   * - ``KS coefficent D``
     - ``1.36``
     - Coefficient of the critical value in the Kolmogorov-Smirnov test
       (1.36 corresponds to a significance level of 0.05).

wham_settings
-------------

Defaults for :func:`~cowboe.cowboe_wham`. Each can also be passed to the
function directly.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Key
     - Default
     - Meaning
   * - ``metadatafile``
     - ``list.txt``
     - Name of the WHAM metadata file.
   * - ``hist_min``, ``hist_max``
     - ``2.0``, ``14.5``
     - Range of the histogram along the reaction coordinate.
   * - ``num_bins``
     - ``100``
     - Number of histogram bins.
   * - ``tol``
     - ``0.0001``
     - Convergence tolerance.
   * - ``temp``
     - ``300.0``
     - Temperature in K.
   * - ``numpad``
     - ``0``
     - Padding value; 0 for a non-periodic reaction coordinate.

Changing the defaults permanently
---------------------------------

``update`` lasts for one Python session. To change a default for good, put
the ``update`` calls at the top of your own script, or edit the
``common_settings`` and ``wham_settings`` dicts at the end of
``cowboe/cowboe.py`` in a source checkout.
