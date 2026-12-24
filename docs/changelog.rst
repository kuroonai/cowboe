Changes
=======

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
