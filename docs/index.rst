COWBOE
======

**Construction Of Windows Based On free Energy**

COWBOE is a Python tool that chooses the windows and force constants for
umbrella sampling from a rough estimate of the free energy profile. Sampling
effort goes where the potential of mean force (PMF) is steep instead of being
spread uniformly along the reaction coordinate.

.. code-block:: sh

   pip install cowboe

.. figure:: _static/windows.jpg
   :width: 70%
   :align: center
   :alt: Gradient of a test PMF with the window boundaries chosen by COWBOE

   Window boundaries (dashed) chosen for the example system. Windows are
   narrow where the gradient of the test PMF (solid) is large and wide where
   it is small.

Features
--------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Non-uniform windows

      Builds windows whose width follows the local gradient of a test PMF.
      Two parameters, ``A`` and ``B``, control how narrow and how wide they
      can get.

   .. grid-item-card:: Matched force constants

      Gives every window the harmonic force constant that puts the same
      restraint energy ``V`` at its edges, so narrow windows are stiff and
      wide windows are soft.

   .. grid-item-card:: Sampling budget

      Redistributes the simulation time of a conventional scheme over the
      new windows, equally or in proportion to their width.

   .. grid-item-card:: PMF and fitness

      Wraps Grossfield's WHAM to build the PMF, then scores it against a
      benchmark by maximum deviation and integrated deviation.

   .. grid-item-card:: Nelder-Mead optimization

      Proposes the next ``(A, V)`` point to try with the standard or the
      restricted Nelder-Mead simplex method, and tracks convergence.

   .. grid-item-card:: Sampling diagnostics

      Kolmogorov-Smirnov convergence test per window, overlap coefficient
      between neighbouring windows, and trajectory truncation.

   .. grid-item-card:: Figures included

      Every step writes its figures: gradients, window layouts, harmonic
      potentials, PMF comparisons, simplex steps as a gif and a rotating 3D
      fitness surface.

   .. grid-item-card:: Engine independent

      Works from text files: a PMF, trajectories of the reaction coordinate
      and a WHAM metadata file. Use it with any MD engine.

   .. grid-item-card:: Functions or classes

      Call it with one function per step, or use the classes behind them to
      get results back as values and to optimize more than two parameters.

What it does not do
-------------------

COWBOE does not run molecular dynamics. It produces the window definitions
for your MD engine and analyses the trajectories that come back. The
optimization loop is driven by you, one simplex step at a time.

Where to go next
----------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: How it works
      :link: method
      :link-type: doc

      The window width and force constant equations and the full workflow.

   .. grid-item-card:: Quick start
      :link: quickstart
      :link-type: doc

      Run the workflow on the example data shipped with the repository.

   .. grid-item-card:: Settings
      :link: settings
      :link-type: doc

      Adapt the defaults to your system, including the axis limits of the
      figures.

   .. grid-item-card:: Function reference
      :link: api
      :link-type: doc

      Every function with its parameters.

Reference
---------

N. K. Vasudevan, D. Li and L. Xi, "Potential of Mean Force of Short-Chain
Surface Adsorption using Non-Uniform Sampling Windows for Optimal
Computational Efficiency", *Macromolecular Theory and Simulations* **33**,
2300057 (2024). `doi:10.1002/mats.202300057 <https://doi.org/10.1002/mats.202300057>`_

.. toctree::
   :hidden:
   :caption: Guide

   method
   installation
   quickstart
   classes
   files
   settings
   nelder_mead

.. toctree::
   :hidden:
   :caption: Reference

   api
   changelog
   citation
   GitHub repository <https://github.com/kuroonai/cowboe>
   PyPI <https://pypi.org/project/cowboe/>
