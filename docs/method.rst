How it works
============

Why non-uniform windows
-----------------------

Conventional umbrella sampling places equally spaced windows along the
reaction coordinate and uses one force constant for all of them. Where the
PMF is flat this wastes simulation time, and where it is steep a weak
restraint cannot hold the system near the window centre.

COWBOE uses a cheap, low-accuracy "test" PMF to build narrow, stiff windows
in steep regions and wide, soft windows in flat ones. Its two free parameters
are then tuned against a benchmark PMF.

The workflow
------------

1. Gradient of the test PMF
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~cowboe.pmftopoints` fits a polynomial to the test PMF, differentiates
it, and interpolates the absolute gradient onto a fine grid.

2. Window construction
~~~~~~~~~~~~~~~~~~~~~~

:func:`~cowboe.cowboe` walks along the reaction coordinate :math:`\xi` from
its far end and sets the width :math:`w` of each window from the largest
gradient inside it:

.. math::

   w = \frac{1}{\dfrac{\left|dF/d\xi\right|_{\max}}{A} + \dfrac{1}{B}}

:math:`B` is the widest window allowed, reached when the PMF is flat.
:math:`A` controls how quickly windows narrow as the gradient grows. The
width depends on the maximum gradient inside the window, which in turn
depends on the width, so each window edge is found iteratively by bisection.

3. Force constants
~~~~~~~~~~~~~~~~~~

Each window gets a harmonic restraint
:math:`U(\xi) = \tfrac{1}{2} K (\xi - \xi_0)^2` whose energy at the window
edge equals :math:`V`:

.. math::

   K = \frac{2V}{(w/2)^2}

.. figure:: _static/potentials.jpg
   :width: 70%
   :align: center
   :alt: Harmonic restraint potentials of the generated windows

   Restraint potentials of the 14 windows built for the example system with
   ``A=3.5``, ``B=2.0`` and ``V=0.8``. Every parabola reaches ``V`` at the
   edge of its window.

4. Sampling time
~~~~~~~~~~~~~~~~

The total simulation budget of the conventional scheme is redistributed over
the new windows, either equally or in proportion to their width.

5. Run and compare
~~~~~~~~~~~~~~~~~~

You run the umbrella sampling simulations with the generated windows, build
the PMF with WHAM through :func:`~cowboe.cowboe_wham`, and score it against a
benchmark PMF with :func:`~cowboe.cowboefit`. The score is the maximum
deviation between the two curves; the integrated deviation is reported too.

.. figure:: _static/fitness.jpg
   :width: 70%
   :align: center
   :alt: Test and benchmark PMF with the maximum deviation marked

   Fitness of one parameter combination: the largest vertical distance
   between its PMF and the benchmark.

6. Optimize A and V
~~~~~~~~~~~~~~~~~~~

:func:`~cowboe.cowboeNM` and :func:`~cowboe.cowboeRNM` take three evaluated
``(A, V, fitness)`` points and return the candidate Nelder-Mead moves in
:math:`(\ln A, V)` space. You evaluate the suggested point with steps 2 to 5
and repeat. See :doc:`nelder_mead`.
