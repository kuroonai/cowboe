Settings
========

Defaults live in ``SETTINGS``, a dictionary with two sections: ``'common'``
and ``'wham'``. Change them with :func:`~cowboe.update_settings` before
calling the functions that use them; the change lasts for the rest of the
session.

.. code-block:: python

   from cowboe import update_settings, settings_update

   update_settings('common', {'param_B': 2.5})
   update_settings('wham', {'temp': 298.0})

   settings_update()   # prints every setting and its current value

``update_settings`` rejects names it does not know, so a misspelled setting
is reported instead of being silently ignored.

.. admonition:: Scripts written for versions before 1.2

   ``cowboe_settings`` and ``wham_settings`` still exist and are the same two
   sections. They also accept the old key names, so
   ``cowboe_settings.update({'param B': 2.5})`` keeps working. The old names
   are listed in :ref:`old-setting-names`.

Every class also takes its own ``settings`` dictionary, which leaves the
shared defaults untouched:

.. code-block:: python

   from cowboe import SETTINGS, WindowCalculator

   mine = dict(SETTINGS['common'], conv_min_first_window=1.0, conv_min_last_window=20.0)
   calculator = WindowCalculator(mine)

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

   from cowboe import update_settings

   update_settings('common', {'xlim': (2, 16), 'ylim': (-0.5, 16)})

These are the values used for the figures in the paper.

Fix one axis only
~~~~~~~~~~~~~~~~~

.. code-block:: python

   update_settings('common', {'xlim': (0, 20)})   # y stays automatic

Go back to automatic
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   update_settings('common', {'xlim': None, 'ylim': None})

Different limits for different figures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same two settings are shared by every figure, and a PMF and its gradient
usually need different y ranges. Change the setting between calls:

.. code-block:: python

   # gradient figures: |dF/dξ| up to about 12 kcal/mol/Å
   update_settings('common', {'xlim': (2, 16), 'ylim': (0, 12)})
   pmftopoints(location='.', testpmf='test_pmf.txt')
   cowboe(A=3.5, V=0.8, sc=8, name='point3', subtype='run', location='.')

   # PMF figures: free energy up to about 20 kcal/mol
   update_settings('common', {'ylim': (-0.5, 20)})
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
   ``conv_min_first_window`` and ``conv_min_last_window`` below.

Describing your system
----------------------

The conventional-scheme defaults describe the system studied in the paper:
24 windows of width 0.5 between 2.5 and 14.5 Å. They fix the outer edges of
the generated windows and the sampling budget, so set them for your own
system. :func:`~cowboe.pmftopoints` warns when the test PMF does not span the
configured range.

.. code-block:: python

   update_settings('common', {'conv_min_first_window': 1.0,
                           'conv_min_last_window': 20.0,
                           'conventional_window_width': 0.5,
                           'conventional_window_count': 39})

The 'common' section
--------------------

.. list-table::
   :header-rows: 1
   :widths: 32 18 50

   * - Key
     - Default
     - Meaning
   * - ``conv_min_first_window``
     - ``2.5``
     - Centre of the first conventional window. Sets the lower edge of the
       generated windows and the default start of the range.
   * - ``conv_min_last_window``
     - ``14.5``
     - Centre of the last conventional window. Sets the upper edge of the
       generated windows and the default end of the range.
   * - ``conventional_window_width``
     - ``0.5``
     - Spacing of the conventional windows. Sets the conventional force
       constant used for comparison.
   * - ``conventional_window_count``
     - ``24``
     - Number of conventional windows. With ``sc``, sets the total sampling
       budget.
   * - ``conventional_force_constant``
     - ``7``
     - Force constant of the conventional scheme (informational).
   * - ``param_B``
     - ``2.0``
     - Default maximum window width.
   * - ``equal_sampling``
     - ``True``
     - Give every window the same sampling time. ``False`` distributes it in
       proportion to window width.
   * - ``polynomial_fit_order``
     - ``12``
     - Order of the polynomial fitted to the test PMF.
   * - ``datapoints``
     - ``100000``
     - Points on the grid the gradient is interpolated onto.
   * - ``xlim``, ``ylim``
     - ``None``
     - Axis limits of the PMF and gradient figures. See :ref:`axis-limits`.
   * - ``reaction_coordinate_unit``
     - ξ in Å
     - Label of the x axis.
   * - ``PMF_unit``
     - kcal/mol
     - Label of the y axis of PMF figures.
   * - ``fig_extension``
     - ``jpg``
     - Format of saved figures, for example ``png`` or ``pdf``.
   * - ``error_bar``
     - ``False``
     - Draw error bars from the third column of PMF files.
   * - ``error_every``
     - ``3``
     - Draw an error bar on every n-th point.
   * - ``markers``, ``colors``, ``linestyles``
     - lists
     - Styles cycled through by ``pmfcompare``.
   * - ``mark_every``, ``marker_size``
     - ``3``, ``10``
     - Marker spacing and size.
   * - ``NM_alpha``, ``NM_gamma``, ``NM_beta``, ``NM_delta``
     - ``1``, ``2``, ``0.5``, ``0.5``
     - Reflection, expansion, contraction and shrink coefficients.
   * - ``KS_coefficient_D``
     - ``1.36``
     - Coefficient of the critical value in the Kolmogorov-Smirnov test
       (1.36 corresponds to a significance level of 0.05).

The 'wham' section
------------------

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

A change lasts for one Python session. To change a default for good, put
the ``update_settings`` calls at the top of your own script, or edit
``SETTINGS`` in ``cowboe/settings.py`` in a source checkout.

.. _old-setting-names:

Setting names before 1.2
------------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Before 1.2
     - Now
   * - ``PMF unit``
     - ``PMF_unit``
   * - ``reaction coordinate unit``
     - ``reaction_coordinate_unit``
   * - ``polynomial fit order``
     - ``polynomial_fit_order``
   * - ``param B``
     - ``param_B``
   * - ``Number of datapoints``
     - ``datapoints``
   * - ``conventional force constant``
     - ``conventional_force_constant``
   * - ``conventional window width``
     - ``conventional_window_width``
   * - ``conventional no of windows``
     - ``conventional_window_count``
   * - ``conv. min of 1st window``
     - ``conv_min_first_window``
   * - ``conv. min of last window``
     - ``conv_min_last_window``
   * - ``fill colour``
     - ``fill_color``
   * - ``error every``
     - ``error_every``
   * - ``error bar``
     - ``error_bar``
   * - ``fig extension``
     - ``fig_extension``
   * - ``KS coefficent D``
     - ``KS_coefficient_D``
   * - ``mark every``
     - ``mark_every``
   * - ``marker size``
     - ``marker_size``
