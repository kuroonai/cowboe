Installation
============

COWBOE needs Python 3.8 or later.

.. code-block:: sh

   pip install cowboe

From source:

.. code-block:: sh

   git clone https://github.com/kuroonai/cowboe.git
   cd cowboe
   pip install .

The dependencies (numpy, scipy, matplotlib, seaborn, pandas and pillow) are
installed automatically. Check the installation with:

.. code-block:: sh

   python -c "import cowboe; print(cowboe.__version__)"

A virtual environment is recommended:

.. tab-set::

   .. tab-item:: venv (Linux/macOS)

      .. code-block:: sh

         python3 -m venv cowboe-env
         source cowboe-env/bin/activate

   .. tab-item:: venv (Windows)

      .. code-block:: bat

         python -m venv cowboe-env
         cowboe-env\Scripts\activate

   .. tab-item:: conda

      .. code-block:: sh

         conda create -n cowboe python=3.12
         conda activate cowboe

External programs
-----------------

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Program
     - Needed by
     - Notes
   * - `WHAM <http://membrane.urmc.rochester.edu/wordpress/?page_id=126>`_ (Grossfield)
     - :func:`~cowboe.cowboe_wham`
     - The ``wham`` executable must be on your ``PATH``. A
       ``FileNotFoundError`` is raised otherwise.
   * - `ffmpeg <https://www.ffmpeg.org/download.html>`_
     - :func:`~cowboe.cowboe3Dsurface`
     - Used to write the rotating surface plot as an mp4. A ``RuntimeError``
       is raised if it is missing.

Library versions
----------------

Version 1.1.0 is tested on Python 3.12 with numpy 2.5, matplotlib 3.11,
scipy 1.18, pandas 3.1 and seaborn 0.13. Version 1.0.9 and earlier need
``numpy<2`` and ``matplotlib<3.6`` for ``cowboefit``, ``NMprogress`` and
``cowboe3Dsurface`` to work.

Running the tests
-----------------

.. code-block:: sh

   pip install ".[test]"
   python -m pytest
