Nelder-Mead steps
=================

:func:`~cowboe.cowboeNM` and :func:`~cowboe.cowboeRNM` do not choose a move.
They return every candidate point for the current simplex, and you pick one
by evaluating points in the order below. Lower fitness is better. The
restricted variant skips the expansion.

.. code-block:: python

   from cowboe import cowboeNM

   moves = cowboeNM(A=[2.0, 2.9, 3.5],
                    V=[0.75, 0.87, 0.80],
                    fit=[1.9834, 1.3844, 4.7587])
   # {'reflection':   [1.6571, 0.82],
   #  'expansion':    [1.1403, 0.83],
   #  'in_contract':  [2.9033, 0.805],
   #  'out_contract': [1.9977, 0.815],
   #  'shrink_worst': [3.1859, 0.835],
   #  'shrink_other': [2.4083, 0.81]}

Each entry is the ``[A, V]`` of a candidate point. The moves are computed in
``(ln A, V)`` space and converted back.

.. figure:: _static/nm_moves.jpg
   :width: 75%
   :align: center
   :alt: A simplex with its centroid and reflected point

   The simplex above with its best, worst and other vertex, the centroid and
   the reflected point. One such figure is written per candidate move.

Choosing a move
---------------

.. code-block:: text

   compute the centroid of the best and second-best points
   evaluate the reflected point

   if reflected is better than the best point:
       evaluate the expanded point                      (cowboeNM only)
       replace the worst point with the better of reflected and expanded

   else if reflected is better than the second-best point:
       replace the worst point with reflected

   else if reflected is better than the worst point:
       evaluate the outward contracted point
       if it is better than reflected: replace the worst point with it
       else: shrink the simplex towards the best point

   else:
       evaluate the inward contracted point
       if it is better than the worst point: replace the worst point with it
       else: shrink the simplex towards the best point

   stop when the fitness values of the simplex agree within your tolerance

"Evaluate" means: build the windows for that ``(A, V)`` with
:func:`~cowboe.cowboe`, run the simulations, compute the PMF and score it
with :func:`~cowboe.cowboefit`.

Tracking progress
-----------------

Record each simplex as three rows of ``(A, V, fitness)`` and pass the
history to :func:`~cowboe.progressfile`. :func:`~cowboe.NMprogress` then
plots every step, the area of the simplex and the stopping criterion (the
root-mean-square deviation of the three fitness values), and
:func:`~cowboe.cowboe3Dsurface` draws the fitness surface.

.. figure:: _static/nm_steps.gif
   :width: 70%
   :align: center
   :alt: Animation of successive Nelder-Mead simplexes

The coefficients of the moves are the settings ``NM_alpha`` (reflection),
``NM_gamma`` (expansion), ``NM_beta`` (contraction) and ``NM_delta``
(shrink). See :doc:`settings`.
