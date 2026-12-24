Function reference
==================

All functions take keyword arguments only and are imported from the top
level of the package:

.. code-block:: python

   from cowboe import pmftopoints, cowboe, cowboefit

.. currentmodule:: cowboe

Window construction
-------------------

.. autofunction:: pmftopoints
.. autofunction:: cowboe

PMF and fitness
---------------

.. autofunction:: cowboe_wham
.. autofunction:: cowboefit
.. autofunction:: cowboe_pmfplot
.. autofunction:: pmfcompare
.. autofunction:: pmfdiff

Nelder-Mead optimization
------------------------

.. autofunction:: cowboeNM
.. autofunction:: cowboeRNM
.. autofunction:: progressfile
.. autofunction:: NMprogress
.. autofunction:: cowboe3Dsurface

Trajectory and sampling checks
------------------------------

.. autofunction:: cowboeKS
.. autofunction:: cowboe_OVL
.. autofunction:: cowboe_trajcut

Settings
--------

.. autofunction:: settings_update

``cowboe_settings`` and ``wham_settings`` are the dictionaries holding the
defaults. See :doc:`settings`.
