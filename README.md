# COWBOE

## _Construction Of Windows Based On free Energy_

[![Xi Research Group](https://xiresearch.org/wp-content/uploads/2019/11/xiresearch-withcolor5-300x96.png)](https://xiresearch.org/)

COWBOE is a Python 3 tool that chooses the windows and force constants for
[umbrella sampling](https://en.wikipedia.org/wiki/Umbrella_sampling) from a rough
estimate of the free energy profile, so that sampling effort goes where the
potential of mean force (PMF) is steep instead of being spread uniformly.

It is the reference implementation of the method described in:

> N. K. Vasudevan, D. Li and L. Xi, "Potential of Mean Force of Short-Chain Surface
> Adsorption using Non-Uniform Sampling Windows for Optimal Computational
> Efficiency", _Macromolecular Theory and Simulations_ **33**, 2300057 (2024).
> [doi:10.1002/mats.202300057](https://doi.org/10.1002/mats.202300057)

**Documentation: <https://kuroonai.github.io/cowboe/>**

## Contents

- [Why non-uniform windows](#why-non-uniform-windows)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Classes and functions](#classes-and-functions)
- [Input files](#input-files)
- [Output files](#output-files)
- [Settings](#settings)
- [Nelder-Mead steps](#nelder-mead-steps)
- [Testing](#testing)
- [Changes](#changes)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## Why non-uniform windows

Conventional umbrella sampling places equally spaced windows along the reaction
coordinate and uses one force constant for all of them. Where the PMF is flat this
wastes simulation time, and where it is steep a weak restraint cannot hold the
system near the window centre. COWBOE uses a cheap, low-accuracy "test" PMF to
build narrow, stiff windows in steep regions and wide, soft windows in flat ones,
and then tunes its two free parameters against a benchmark PMF.

## How it works

1. **Gradient of the test PMF.** `pmftopoints` fits a polynomial to the test PMF,
   differentiates it, and interpolates the absolute gradient onto a fine grid.

2. **Window construction.** `cowboe` walks along the reaction coordinate from its
   far end and sets each window's width from the largest gradient inside it:

   ```text
   w = 1 / ( |dF/dξ|max / A  +  1 / B )
   ```

   `B` is the widest window allowed (reached when the PMF is flat) and `A` controls
   how quickly windows narrow as the gradient grows. Because the width depends on
   the maximum gradient inside the window, which depends on the width, each window
   edge is found iteratively by bisection.

3. **Force constants.** Each window gets a harmonic restraint whose energy at the
   window edge equals `V`:

   ```text
   K = 2V / (w/2)²        with        U(ξ) = ½ K (ξ − ξ₀)²
   ```

4. **Sampling time.** The total simulation budget of the conventional scheme is
   redistributed over the new windows, either equally or in proportion to width.

5. **Run and compare.** You run the umbrella sampling simulations with the generated
   windows, build the PMF with WHAM (`cowboe_wham`), and score it against a
   benchmark PMF with `cowboefit`, which reports the maximum deviation and the
   integrated deviation between the two curves.

6. **Optimize `A` and `V`.** `cowboeNM` and `cowboeRNM` take three evaluated
   `(A, V, fitness)` points and return the candidate Nelder-Mead moves in
   `(ln A, V)` space. You evaluate the suggested point (steps 2 to 5) and repeat.

COWBOE does not run molecular dynamics. It produces the window definitions for
your MD engine and analyses the trajectories that come back, so the optimization
loop is driven by you, one simplex step at a time.

## Installation

COWBOE needs Python 3.8 or later.

```sh
pip install cowboe
```

Or from source:

```sh
git clone https://github.com/kuroonai/cowboe.git
cd cowboe
pip install .
```

The dependencies (numpy, scipy, matplotlib, seaborn, pandas and pillow) are
installed automatically.

Check the installation:

```sh
python -c "import cowboe"
```

A virtual environment is recommended:

```sh
# venv (Linux/macOS)
python3 -m venv cowboe-env && source cowboe-env/bin/activate

# venv (Windows)
python -m venv cowboe-env && cowboe-env\Scripts\activate

# conda
conda create -n cowboe python=3.9 && conda activate cowboe
```

### External programs

| Program | Needed by | Notes |
| --- | --- | --- |
| [WHAM](http://membrane.urmc.rochester.edu/wordpress/?page_id=126) (Grossfield) | `cowboe_wham` | The `wham` executable must be on your `PATH`; a `FileNotFoundError` is raised otherwise. |
| [ffmpeg](https://www.ffmpeg.org/download.html) | `cowboe3Dsurface` | Used to write the rotating surface plot as an mp4; a `RuntimeError` is raised if it is missing. |

### Library versions

Version 1.2.0 is tested on Python 3.12 with numpy 2.5, matplotlib 3.11, scipy 1.18,
pandas 3.1 and seaborn 0.13. Version 1.0.9 and earlier need `numpy<2` and
`matplotlib<3.6` for `cowboefit`, `NMprogress` and `cowboe3Dsurface` to work.

## Quick start

The [examples](examples/) folder contains a test PMF, a benchmark PMF, and the
trajectories of two umbrella sampling runs (`benchmark`, the conventional 24-window
scheme, and `3`, a 14-window COWBOE scheme).
[examples/examples.py](examples/examples.py) runs the whole workflow on that data:

```sh
python examples/examples.py
```

The same steps, condensed:

```python
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')   # write figures to disk without opening windows

from cowboe import (pmftopoints, cowboe, cowboe_wham, cowboefit, pmfcompare, pmfdiff,
                    cowboe_pmfplot, cowboeNM, cowboeRNM, progressfile, NMprogress,
                    cowboe3Dsurface, cowboeKS, cowboe_OVL, cowboe_trajcut,
                    cowboe_settings, wham_settings, settings_update)

ex = os.path.abspath('examples')   # run from the repository root
os.chdir(ex)                       # output is written to the current directory

# 1. Test PMF -> gradient -> variables.npz (written to `location`)
pmftopoints(location=ex, testpmf='test_pmf.txt', order=12)

# 2. Build windows for one parameter combination.
#    sc is the sampling per window (ns) of the conventional scheme; it sets the
#    total simulation budget that is redistributed over the new windows.
cowboe(A=3.5, B=2.0, V=0.8, sc=8, name='point3', subtype='100mc',
       location=ex, equal_sampling=True)
# -> point3/A=3.5_B=2.0_V=0.8.txt lists left, middle, right, force constant and
#    sampling time for each of the 14 windows.

# 3. After running the simulations: PMF from trajectories (requires wham).
#    benchmark.txt and 3.txt are already in the examples folder.
if shutil.which('wham'):
    for run in ('benchmark', '3'):
        cowboe_wham(name=run + '.txt', location=os.path.join(ex, run),
                    MCtrials=0, hist_min=2.0, hist_max=14.5, num_bins=100,
                    tol=0.0001, temp=298, numpad=0, metadatafile='list.txt')

# 4. Plot and score against the benchmark.
cowboe_pmfplot(pmf='benchmark.txt', name='benchmark')
pmfdiff(pmf1='benchmark.txt', pmf2='3.txt', name='benchmark_minus_3')
pmfcompare(pmfs=['benchmark.txt', '3.txt'], name='benchmark_vs_3',
           splices=[8, 10], lloc='outside', markzero=False)
result = cowboefit(test='3.txt', bench='benchmark.txt', frommin=False)
# result['absolute maximum deviation'] -> 4.7587 (kcal/mol)

# 5. Candidate Nelder-Mead moves for a simplex of three evaluated points.
A   = [2.0, 2.9, 3.5]
V   = [0.75, 0.87, 0.80]
fit = [1.9834, 1.3844, 4.7587]
moves = cowboeNM(A=A, V=V, fit=fit)     # includes the expansion move
moves = cowboeRNM(A=A, V=V, fit=fit)    # restricted: no expansion
# -> {'reflection': [1.6571, 0.82], 'in_contract': [2.9033, 0.805], ...}

# 6. Record and visualize the simplex history (n x 3 x 3: A, V, fitness).
history = np.array([[[2.0,    0.75,   1.9943],
                     [2.9,    0.87,   1.8232],
                     [3.5,    0.80,   4.7636]],
                    [[2.0,    0.75,   1.9943],
                     [2.9,    0.87,   1.8232],
                     [1.6571, 0.82,   0.9899]]])
progressfile(points=history)                      # writes progress.txt
NMprogress(progressfile='progress.txt')           # per-step figures and a gif
if shutil.which('ffmpeg'):
    cowboe3Dsurface(progressfile='progress.txt')  # mp4, requires ffmpeg

# 7. Sampling diagnostics on a set of trajectories.
traj = os.path.join(ex, '3')
cowboeKS(location=traj, listfile='list.txt', percentage=85)
cowboe_OVL(location=traj, listfile='list.txt', name='3', distplot=False)
cowboe_trajcut(location=traj, listfile='list.txt', name='3',
               percentage=50.0, start=0)

# Print the current defaults and how to change them.
settings_update()
```

## Classes and functions

Everything is imported from the top level: `from cowboe import WindowCalculator`.
Full documentation is on the [documentation site](https://kuroonai.github.io/cowboe/api.html).

| Name | Purpose |
| --- | --- |
| `pmf_to_points(location, test_pmf, order)` | Smooth the test PMF, compute its gradient, and save the result as `variables.npz` in `location`. |
| `cowboe(param_a, param_v, sampling_considered, name, location, ...)` | Build windows, force constants and sampling times for one parameter combination; write the table, log and figures to a folder called `name`. Returns the result. |
| `WindowCalculator` | The window construction method on its own. `build(...)` returns windows, force constants and sampling times without writing files. |
| `cowboe_wham(location, name, mc_trials, ...)` | Run Grossfield's WHAM on the trajectories in `location`. Raises an error if `wham` is missing or fails. |
| `ComparisonAnalyzer` | `calculate_pmf_difference` (fitness of a test PMF against a benchmark), `compare_pmfs` (several PMFs on one figure), `plot_difference` (two PMFs and their absolute difference). |
| `PMFPlotter` | `plot_pmf`: a single PMF. |
| `NelderMead` | `optimize`: candidate Nelder-Mead moves for a three-point `(A, V)` simplex, with or without the expansion move. |
| `GeneralizedNelderMead` | `optimize`: candidate moves for any number of parameters, with optional log scaling per parameter. |
| `create_progress_file(points)` | Write an `n x 3 x 3` array of simplexes to `progress.txt`. |
| `NMProgressAnalyzer` | `analyze_progress`: plot each simplex, its area and the stopping criterion; assemble a gif. |
| `SurfacePlotter` | `create_surface_plot`: rotating 3D surface of fitness over `(ln A, V)`, saved as mp4. |
| `KSAnalyzer` | `analyze_distributions`: Kolmogorov-Smirnov test per window, comparing the full trajectory with its first part, as a convergence check. |
| `OverlapAnalyzer` | `calculate_overlap`: overlap coefficient between the distributions of neighbouring windows. |
| `TrajectoryProcessor` | `slice_trajectories`: write truncated copies of the trajectories. |
| `update_settings(section, values)`, `settings_update()` | Change settings; print the current settings. |

### Function names before 1.2

The functions of earlier versions are still there and call the classes above, so
scripts written for 1.0 and 1.1 run unchanged: `pmftopoints`, `cowboefit`,
`pmfcompare`, `pmfdiff`, `cowboe_pmfplot`, `cowboeNM`, `cowboeRNM`, `progressfile`,
`NMprogress`, `cowboe3Dsurface`, `cowboeKS`, `cowboe_OVL` and `cowboe_trajcut`.
`cowboe` and `cowboe_wham` also accept their old argument names (`A`, `B`, `V`,
`sc`, `MCtrials`). The quick start above uses these names.

### Using the classes

```python
from cowboe import (pmf_to_points, WindowCalculator, ComparisonAnalyzer,
                    NelderMead, GeneralizedNelderMead)

# Windows for several values of A, without writing any files
points = pmf_to_points(location='examples', test_pmf='test_pmf.txt')
calculator = WindowCalculator()
for a in (2.0, 2.9, 3.5):
    result = calculator.build(points['x'], points['y'], points['extremes'],
                              param_a=a, param_v=0.8, sampling_considered=8)
    print(a, result['count'], result['force_constants'].max())

# Fitness against the benchmark
fitness = ComparisonAnalyzer().calculate_pmf_difference(
    'examples/3.txt', 'examples/benchmark.txt', from_min=False)

# Nelder-Mead moves for (A, V) ...
moves = NelderMead().optimize(a_values=[2.0, 2.9, 3.5], v_values=[0.75, 0.87, 0.80],
                              fitness_values=[1.9834, 1.3844, 4.7587])

# ... and for three parameters (A, B, V), with A on a log scale
moves = GeneralizedNelderMead().optimize(
    vertices=[[2.0, 2.0, 0.75], [2.9, 2.0, 0.87], [3.5, 2.5, 0.80], [2.4, 1.5, 0.82]],
    fitness_values=[1.98, 1.38, 4.76, 2.10],
    parameter_transforms={0: 'log'})
```

[examples/examples_classes.py](examples/examples_classes.py) runs the whole workflow
this way.

## Input files

| File | Format |
| --- | --- |
| PMF files (`test_pmf.txt`, `benchmark.txt`) | Output of Grossfield's WHAM: tab-separated columns of coordinate, free energy, free energy error, probability, probability error, with a `#` header line. |
| Trajectory files (`*.traj`) | One row per sample. Column 1 is the time step and column 2 is the reaction coordinate; further columns are ignored. The `.traj` extension is required. |
| Metadata file (`list.txt`) | The WHAM metadata file: one line per window with the trajectory file name, window centre, and force constant, plus any optional columns WHAM accepts. Lines must be in window order. |

## Output files

`cowboe(...)` creates a folder named after `name` in the current directory.

| File | Contents |
| --- | --- |
| `A=<A>_B=<B>_V=<V>.txt` and `.npy` | One row per window: left edge, centre, right edge, force constant, sampling time (ns). This is what you feed to your MD setup. |
| `K-<A>-<B>.txt` | Force constant per window. |
| `LOG_<A>_<B>.txt` | Step-by-step log of the window search. |
| `*.jpg` | Diagnostic figures: initial guess, harmonic potentials, window widths and force constants, and a check of each width against its target. |

Two further figures, `windowdist_<A>_<B>.jpg` and `potentialwellcowboe_<A>_<B>.jpg`,
are written to `location`.

## Settings

Defaults live in `SETTINGS`, a dictionary with a `'common'` and a `'wham'` section.
Change them at run time with `update_settings`, which rejects names it does not know:

```python
from cowboe import update_settings

update_settings('common', {'conv_min_first_window': 1.0,
                        'conv_min_last_window': 20.0,
                        'conventional_window_count': 39})
update_settings('wham', {'temp': 298.0})
```

**The conventional-scheme defaults describe the system studied in the paper**
(24 windows of width 0.5 between 2.5 and 14.5 Å). They fix the outer edges of the
generated windows and the sampling budget, so set them for your own system.
`pmftopoints` warns when the test PMF does not span the configured range.

| Key | Default | Meaning |
| --- | --- | --- |
| `conv_min_first_window` | `2.5` | Centre of the first conventional window; also the default start of the reaction coordinate range. |
| `conv_min_last_window` | `14.5` | Centre of the last conventional window; also the default end of the range. |
| `conventional_window_width` | `0.5` | Spacing of the conventional windows. Sets the conventional force constant used for comparison. |
| `conventional_window_count` | `24` | Number of conventional windows. With `sc`, sets the total sampling budget. |
| `param_B` | `2.0` | Default maximum window width. |
| `polynomial_fit_order` | `12` | Order of the polynomial fitted to the test PMF. |
| `xlim`, `ylim` | `None`, `None` | Axis limits of the PMF and gradient figures as `(min, max)`. `None` autoscales. The paper's figures used `(2, 16)` and `(-0.5, 16)`. |
| `reaction_coordinate_unit`, `PMF_unit` | Å, kcal/mol | Axis labels. |
| `NM_alpha`, `NM_gamma`, `NM_beta`, `NM_delta` | `1`, `2`, `0.5`, `0.5` | Reflection, expansion, contraction and shrink coefficients. |
| `fig_extension` | `jpg` | Format of saved figures. |
| `error_bar` | `False` | Draw error bars from the third column of PMF files. |

`settings_update()` prints the complete list.

`cowboe_settings` and `wham_settings` from earlier versions are still available.
They are the same two sections and also accept the key names used before 1.2
(for example `'param B'` for `'param_B'`), so existing scripts keep working.

### Axis limits (`xlim`, `ylim`)

`xlim` and `ylim` set the axis range of the PMF and gradient figures written by
`pmf_to_points`, `cowboe` and `compare_pmfs`. Each is `None` (matplotlib chooses the
range from the data, the default) or a `(min, max)` pair.

```python
from cowboe import update_settings

update_settings('common', {'xlim': (2, 16), 'ylim': (-0.5, 16)})  # fix both axes
update_settings('common', {'xlim': (0, 20)})                      # fix x only
update_settings('common', {'xlim': None, 'ylim': None})           # back to automatic
```

Set them before calling the plotting function; the change lasts for the session.
The same two settings apply to every figure, so change `ylim` between calls if the
gradient and the PMF need different ranges. They only affect how figures are drawn,
not the windows or fitness values.

## Nelder-Mead steps

`cowboeNM` and `cowboeRNM` do not choose a move. They return every candidate point
for the current simplex, and you pick one by evaluating points in the order below
(lower fitness is better). The restricted variant skips the expansion.

```text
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
```

`NMprogress` plots the stopping criterion (the root-mean-square deviation of the
three fitness values) for each recorded step.

## Testing

```sh
pip install ".[test]"
python -m pytest
```

The tests run the workflow on the example data and check, among other things,
that `A=3.5, B=2.0, V=0.8` reproduces the 14 windows of example run `3`, that its
fitness against the benchmark is 4.7587, and that the classes and the earlier
function names give the same results. They also run on GitHub Actions.

## Changes

**1.2.0** reorganises the single module into classes. Scripts written for 1.1 run
unchanged, and window positions, force constants, sampling times and fitness values
are identical. New: the classes listed above, `GeneralizedNelderMead` for more than
two parameters, results returned as values, explicit argument names, and
`update_settings` with snake_case setting names.

**1.1.0** made the package work with numpy 2 and current matplotlib and seaborn,
fixed relative paths and error reporting, and set `xlim`/`ylim` to autoscale by
default.

The full list is in the [changelog](https://kuroonai.github.io/cowboe/changelog.html).

## Repository layout

| Path | Contents |
| --- | --- |
| [cowboe/](cowboe/) | The package: `windows.py`, `comparison.py`, `neldermead.py`, `trajectory.py`, `wham.py`, `plotting.py`, `settings.py`, and `legacy.py` with the function names of earlier versions. |
| [examples/](examples/) | Test and benchmark PMFs, trajectories for two runs, and a walkthrough script. |
| [tests/](tests/) | Regression tests built on the example data. |
| [docs/](docs/) | Sphinx sources of the [documentation site](https://kuroonai.github.io/cowboe/). |

## Citation

If you use COWBOE, please cite:

```bibtex
@article{vasudevan2024potential,
  title     = {Potential of Mean Force of Short-Chain Surface Adsorption using Non-Uniform Sampling Windows for Optimal Computational Efficiency},
  author    = {Vasudevan, Naveen Kumar and Li, Dongyang and Xi, Li},
  journal   = {Macromolecular Theory and Simulations},
  volume    = {33},
  number    = {1},
  pages     = {2300057},
  year      = {2024},
  publisher = {Wiley Online Library},
  doi       = {10.1002/mats.202300057}
}
```

If you use `cowboe_wham`, please also cite WHAM:

> A. Grossfield, "WHAM: the weighted histogram analysis method",
> <http://membrane.urmc.rochester.edu/wordpress/?page_id=126>

## License

[GNU General Public License v3.0](LICENSE.txt)
