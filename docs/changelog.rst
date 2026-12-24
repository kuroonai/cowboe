Changes
=======

1.2.0
-----

The single module is reorganised into classes. Scripts written for 1.1 run
unchanged, and window positions, force constants, sampling times and fitness
values are identical to 1.1.0.

- New classes: :class:`~cowboe.WindowCalculator`,
  :class:`~cowboe.ComparisonAnalyzer`, :class:`~cowboe.PMFPlotter`,
  :class:`~cowboe.NelderMead`, :class:`~cowboe.NMProgressAnalyzer`,
  :class:`~cowboe.SurfacePlotter`, :class:`~cowboe.KSAnalyzer`,
  :class:`~cowboe.OverlapAnalyzer` and :class:`~cowboe.TrajectoryProcessor`.
  The earlier function names call them; see :ref:`legacy-functions`.
- :class:`~cowboe.GeneralizedNelderMead` proposes Nelder-Mead moves for any
  number of parameters, with optional log or custom scaling per parameter.
- :meth:`WindowCalculator.build <cowboe.WindowCalculator.build>` computes
  windows, force constants and sampling times without writing any file.
- Functions and methods return their results: :func:`~cowboe.cowboe` returns
  the window table, the Kolmogorov-Smirnov and overlap analyses return their
  statistics, and so on.
- Explicit arguments instead of ``**kwargs``: ``cowboe(param_a=..., param_v=...,
  sampling_considered=...)``. The old names (``A``, ``V``, ``sc``, ...) are
  still accepted.
- Settings live in ``SETTINGS`` with snake_case names and are changed with
  :func:`~cowboe.update_settings`, which rejects unknown names.
  ``cowboe_settings`` and ``wham_settings`` remain and accept the old names.
- Every class accepts its own ``settings`` dictionary.
- The intermediate file written by ``pmf_to_points`` is now ``variables.npz``,
  which holds plain arrays, instead of a pickle. A pickle can run code when
  it is loaded, so a ``variables.pkl`` from an earlier version is no longer
  read: run ``pmf_to_points`` again to recreate it.
- :func:`~cowboe.cowboe` no longer changes the working directory or redirects
  ``sys.stdout`` while it runs, and also saves the sampling-time figure.

1.1.0
-----

- Works with numpy 2 and current matplotlib and seaborn (``cowboefit``,
  ``NMprogress``, ``cowboe3Dsurface``, the distribution plots and the
  trajectory file listing used removed or deprecated APIs).
- ``location`` arguments can be relative paths.
- ``cowboe_wham`` raises ``FileNotFoundError`` when ``wham`` is not installed
  and ``RuntimeError`` when it fails, instead of reporting success.
- ``pmfdiff`` accepts PMF files with different numbers of rows.
- ``cowboe_pmfplot(splice=...)`` and ``cowboe_OVL(distplot=...)`` are
  optional.
- The working directory and ``sys.stdout`` are restored if ``cowboe``,
  ``pmftopoints``, ``cowboe_wham`` or ``NMprogress`` fails part-way.
- ``xlim`` and ``ylim`` default to ``None`` (autoscale). See
  :ref:`axis-limits` to restore fixed axes.
- ``cowboefit``, ``cowboeNM`` and ``cowboeRNM`` return plain Python floats.
- Installed as a regular package; ``shapely`` and ``imageio`` are no longer
  required. Python 3.8 or later is required.
- Window positions, force constants, sampling times and fitness values are
  unchanged from 1.0.9.

1.0.9
-----

Version accompanying the publication.
