Input and output files
======================

Input files
-----------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Format
   * - PMF files (``test_pmf.txt``, ``benchmark.txt``)
     - Output of Grossfield's WHAM: tab-separated columns of coordinate,
       free energy, free energy error, probability, probability error, with
       a ``#`` header line.
   * - Trajectory files (``*.traj``)
     - One row per sample. Column 1 is the time step and column 2 is the
       reaction coordinate; further columns are ignored. The ``.traj``
       extension is required.
   * - Metadata file (``list.txt``)
     - The WHAM metadata file: one line per window with the trajectory file
       name, window centre, and force constant, plus any optional columns
       WHAM accepts. Lines must be in window order.

Output of cowboe()
------------------

:func:`~cowboe.cowboe` creates a folder named after ``name`` in the current
directory.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File
     - Contents
   * - ``A=<A>_B=<B>_V=<V>.txt`` and ``.npy``
     - One row per window: left edge, centre, right edge, force constant,
       sampling time (ns). This is what you feed to your MD setup.
   * - ``K-<A>-<B>.txt``
     - Force constant per window.
   * - ``LOG_<A>_<B>.txt``
     - Step-by-step log of the window search.
   * - ``*.jpg``
     - Diagnostic figures: initial guess, harmonic potentials, window widths
       and force constants, and a check of each width against its target.

Two further figures, ``windowdist_<A>_<B>.jpg`` and
``potentialwellcowboe_<A>_<B>.jpg``, are written to ``location``.

Output of the other functions
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Writes
   * - :func:`~cowboe.pmftopoints`
     - ``variables.npz``, ``pol_smooth-grad.txt`` and three figures, in
       ``location``.
   * - :func:`~cowboe.cowboe_wham`
     - The PMF file and ``wham_output.txt`` in ``location``; the PMF file is
       also copied to the current directory.
   * - :func:`~cowboe.cowboefit`
     - ``clean_<file>`` copies of both PMFs on their common grid, and two
       figures, in the current directory.
   * - :func:`~cowboe.cowboeNM`, :func:`~cowboe.cowboeRNM`
     - One figure per candidate move, in the current directory.
   * - :func:`~cowboe.progressfile`
     - ``progress.txt`` in the current directory.
   * - :func:`~cowboe.NMprogress`
     - A time-stamped ``cowboe_NM_steps_...`` folder with one figure per
       simplex, a gif, and area and stopping-criterion plots.
   * - :func:`~cowboe.cowboeKS`, :func:`~cowboe.cowboe_OVL`
     - Figures in ``location``; ``cowboe_OVL`` also writes ``OVL-<name>.txt``
       and ``.npy`` to the current directory.
   * - :func:`~cowboe.cowboe_trajcut`
     - A ``<name>_<percentage>_percentage_<start>`` folder in ``location``
       with the truncated trajectories and a copy of the metadata file.
