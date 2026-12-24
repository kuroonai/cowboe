"""
Tests of the class-based API introduced in 1.2: that it gives the same
numbers as the functions it replaces, and of what is new in it.
"""
import os
import warnings

import numpy as np
import pytest

import cowboe as cw

from test_cowboe import make_trajectories

warnings.filterwarnings('ignore')

A, V, FIT = [2.0, 2.9, 3.5], [0.75, 0.87, 0.80], [1.9834, 1.3844, 4.7587]


@pytest.fixture
def points(workdir):
    return cw.pmf_to_points(location='.', test_pmf='test_pmf.txt', order=12)


# ----------------------------------------------------------------- settings
def test_settings_views_share_storage(monkeypatch):
    monkeypatch.setitem(cw.SETTINGS['common'], 'param_B', 2.0)
    assert cw.cowboe_settings['param B'] == 2.0

    cw.cowboe_settings.update({'param B': 3.0})
    assert cw.SETTINGS['common']['param_B'] == 3.0
    assert cw.cowboe_settings['param_B'] == 3.0
    assert 'param B' in cw.cowboe_settings
    assert 'param B' not in cw.SETTINGS['common']

    cw.update_settings('common', {'conv. min of 1st window': 2.5, 'param_B': 2.0})
    assert cw.SETTINGS['common']['conv_min_first_window'] == 2.5
    assert cw.SETTINGS['common']['param_B'] == 2.0


def test_update_settings_rejects_unknown():
    with pytest.raises(ValueError):
        cw.update_settings('nonsense', {})
    with pytest.raises(KeyError, match='xlimit'):
        cw.update_settings('common', {'xlimit': (0, 1)})


def test_custom_settings_do_not_touch_defaults(points):
    custom = dict(cw.SETTINGS['common'], conv_min_first_window=3.0)
    result = cw.WindowCalculator(custom).build(points['x'], points['y'], points['extremes'],
                                               param_a=3.5, param_v=0.8, sampling_considered=8)
    assert result['left'][0] == pytest.approx(3.0)
    assert cw.SETTINGS['common']['conv_min_first_window'] == 2.5


# ------------------------------------------------------------------ windows
def test_variables_from_older_versions_are_read_safely(points, workdir):
    import pickle

    # a variables.pkl as written before 1.2, including its tuple of index tuples
    bounds = tuple(tuple(np.arange(i, i + 3)) for i in range(2))
    old = [points['x'], points['y'], points['extremes'], points['y'][points['extremes']],
           points['crest'], points['trough'], bounds]
    os.makedirs('old')
    with open(os.path.join('old', 'variables.pkl'), 'wb') as f:
        pickle.dump(old, f, protocol=-1)
    loaded = cw.FileHandler.load_variables('old')
    np.testing.assert_array_equal(loaded['x'], points['x'])
    np.testing.assert_array_equal(loaded['extremes'], points['extremes'])
    assert cw.cowboe(param_a=3.5, param_v=0.8, sampling_considered=8, name='fromold',
                     location='old')['count'] == 14

    # a pickle that would run code when loaded is refused
    class Payload:
        def __reduce__(self):
            return (os.mkdir, ('pwned',))

    os.makedirs('bad')
    with open(os.path.join('bad', 'variables.pkl'), 'wb') as f:
        pickle.dump([Payload()], f)
    with pytest.raises(pickle.UnpicklingError, match='numpy arrays'):
        cw.FileHandler.load_variables('bad')
    assert not os.path.exists('pwned')

    with pytest.raises(FileNotFoundError, match='pmf_to_points'):
        cw.FileHandler.load_variables('tests-no-such-folder')


def test_window_calculator_without_files(points, examples, workdir):
    before = set(os.listdir('.'))
    result = cw.WindowCalculator().build(points['x'], points['y'], points['extremes'],
                                         param_a=3.5, param_v=0.8, sampling_considered=8)
    assert set(os.listdir('.')) == before, 'build() must not write files'

    assert result['count'] == 14
    reference = np.loadtxt(os.path.join(examples, '3', 'list.txt'), usecols=(1, 2))
    np.testing.assert_allclose(result['middle'], reference[:, 0], rtol=1e-6)
    np.testing.assert_allclose(result['force_constants'], reference[:, 1], rtol=1e-6)


def test_cowboe_new_and_old_argument_names_agree(points):
    new = cw.cowboe(param_a=3.5, param_v=0.8, sampling_considered=8, name='new', location='.')
    old = cw.cowboe(A=3.5, B=2.0, V=0.8, sc=8, name='old', subtype='x', location='.')
    np.testing.assert_array_equal(new['table'], old['table'])
    np.testing.assert_array_equal(np.loadtxt(new['file']), new['table'])
    assert os.path.isfile(new['log'])

    with pytest.raises(TypeError, match='both'):
        cw.cowboe(param_a=3.5, A=3.5, param_v=0.8, sampling_considered=8, name='x', location='.')
    with pytest.raises(TypeError, match='unexpected'):
        cw.cowboe(param_a=3.5, param_v=0.8, sampling_considered=8, name='x', location='.', bogus=1)
    with pytest.raises(TypeError, match='missing'):
        cw.cowboe(param_a=3.5, name='x', location='.')


def test_width_equation_holds_for_every_window(points):
    calculator = cw.WindowCalculator()
    x, y = points['x'], points['y']
    windows, _ = calculator.find_windows(x, y, points['extremes'], 3.5, 2.0)
    targets, _ = calculator.verify_widths(x, y, windows, 3.5, 2.0)
    widths = np.abs(np.diff(windows))
    # every window but the last (cut off where the data ends) has the width
    # the equation gives for the largest gradient inside it, to grid accuracy
    np.testing.assert_allclose(widths[:-1], targets[:-1], atol=2 * abs(x[1] - x[0]))

    assert calculator.calculate_width(0.0, 3.5, 2.0) == pytest.approx(2.0)   # flat PMF: width B
    assert calculator.calculate_width(1e9, 3.5, 2.0) < 1e-6                  # steep PMF: width -> 0


def test_unequal_sampling_follows_width(points):
    result = cw.WindowCalculator().build(points['x'], points['y'], points['extremes'], param_a=3.5,
                                         param_v=0.8, sampling_considered=8, equal_sampling=False)
    total = (12 / 13) * 24 * 8
    assert result['sampling_times'].sum() == pytest.approx(total)
    found = np.abs(np.diff(result['windows']))[::-1]
    np.testing.assert_allclose(result['sampling_times'], total * found / found.sum())


# --------------------------------------------------------------- comparison
def test_comparison_analyzer_matches_cowboefit(workdir):
    new = cw.ComparisonAnalyzer().calculate_pmf_difference('3.txt', 'benchmark.txt', from_min=False)
    old = cw.cowboefit(test='3.txt', bench='benchmark.txt', frommin=False)
    assert new == old
    assert new['absolute maximum deviation'] == pytest.approx(4.7587)

    difference = cw.ComparisonAnalyzer().plot_difference('benchmark.txt', '3.txt', 'diff')
    assert len(difference['coordinate']) == len(difference['difference'])
    assert np.nanmax(difference['difference'][np.isfinite(difference['difference'])]) == pytest.approx(4.7587, abs=1e-3)

    assert os.path.isfile(cw.PMFPlotter().plot_pmf('benchmark.txt', 'single'))


# -------------------------------------------------------------- Nelder-Mead
def test_neldermead_matches_legacy_functions(workdir):
    nm = cw.NelderMead()
    assert nm.optimize(A, V, FIT, plot=False) == cw.cowboeNM(A=A, V=V, fit=FIT)
    assert nm.optimize(A, V, FIT, restricted=True, plot=False) == cw.cowboeRNM(A=A, V=V, fit=FIT)
    with pytest.raises(ValueError, match='3 points'):
        nm.optimize(A + [1.0], V + [1.0], FIT + [1.0])


def test_generalized_neldermead_reduces_to_two_parameters(workdir):
    legacy = cw.cowboeNM(A=A, V=V, fit=FIT)
    moves = cw.GeneralizedNelderMead().optimize(np.c_[A, V], FIT, parameter_transforms={0: 'log'})

    assert moves['order'] == [1, 0, 2]          # best, other, worst
    for new, old in [('reflection', 'reflection'), ('expansion', 'expansion'),
                     ('inner_contraction', 'in_contract'), ('outer_contraction', 'out_contract')]:
        np.testing.assert_allclose(moves[new], legacy[old], atol=5e-5)
    np.testing.assert_allclose(moves['shrink'], [legacy['shrink_other'], legacy['shrink_worst']], atol=5e-5)

    restricted = cw.GeneralizedNelderMead().optimize(np.c_[A, V], FIT, restricted=True)
    assert 'expansion' not in restricted


def test_generalized_neldermead_three_parameters():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    fitness = [4.0, 1.0, 2.0, 3.0]              # worst is the origin
    moves = cw.GeneralizedNelderMead().optimize(vertices, fitness)

    centroid = np.full(3, 1 / 3)                # of the three vertices other than the worst
    np.testing.assert_allclose(moves['reflection'], 2 * centroid)
    np.testing.assert_allclose(moves['expansion'], 3 * centroid)
    np.testing.assert_allclose(moves['inner_contraction'], 0.5 * centroid)
    np.testing.assert_allclose(moves['outer_contraction'], 1.5 * centroid)
    assert moves['order'] == [1, 2, 3, 0]
    assert moves['shrink'].shape == (3, 3)
    np.testing.assert_allclose(moves['shrink'][-1], [0.5, 0.0, 0.0])   # worst, halfway to best


def test_generalized_neldermead_transforms_and_errors():
    nm = cw.GeneralizedNelderMead()
    vertices, fitness = [[1.0, 0.0], [100.0, 0.0], [1.0, 1.0]], [1.0, 3.0, 2.0]
    plain = nm.optimize(vertices, fitness)
    logged = nm.optimize(vertices, fitness, parameter_transforms=['log', None])
    custom = nm.optimize(vertices, fitness, parameter_transforms={0: (np.log10, lambda v: 10 ** v)})
    assert plain['reflection'][0] == pytest.approx(-98.0)
    assert logged['reflection'][0] == pytest.approx(0.01)     # mirrored on the log scale
    np.testing.assert_allclose(custom['reflection'], logged['reflection'])

    with pytest.raises(ValueError, match='n \\+ 1'):
        nm.optimize([[1.0, 2.0], [2.0, 3.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match='equal'):
        nm.optimize(vertices, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match='Unknown transform'):
        nm.optimize(vertices, fitness, parameter_transforms={0: 'sqrt'})


def test_progress_analyzer(workdir):
    history = np.array([[[2.0, 0.75, 1.9943], [2.9, 0.87, 1.8232], [3.5, 0.80, 4.7636]],
                        [[2.0, 0.75, 1.9943], [2.9, 0.87, 1.8232], [1.6571, 0.82, 0.9899]]])
    assert cw.create_progress_file(history, 'history.txt') == 'history.txt'

    summary = cw.NMProgressAnalyzer().analyze_progress('history.txt', fps=2)
    assert os.path.isfile(summary['gif']) and summary['gif'].endswith('FPS_2.gif')
    assert len(summary['areas']) == len(summary['stop_values']) == len(summary['properties']) == 2
    assert summary['stop_values'][0] == pytest.approx(np.std(history[0][:, 2]))

    # area of the first triangle in (ln A, V), by the shoelace formula
    x, y = np.log(history[0][:, 0]), history[0][:, 1]
    shoelace = 0.5 * abs(x[0] * (y[1] - y[2]) + x[1] * (y[2] - y[0]) + x[2] * (y[0] - y[1]))
    assert summary['areas'][0] == pytest.approx(shoelace, abs=1e-7)


# -------------------------------------------------------------- trajectories
def test_trajectory_classes_return_results(workdir):
    make_trajectories('traj')

    ks = cw.KSAnalyzer().analyze_distributions('traj', 'list.txt', 85)
    assert ks['files'] == ['0.traj', '1.traj', '2.traj']
    assert len(ks['p_values']) == len(ks['ks_statistics']) == 3
    # a sample compared with 85 % of itself: no evidence of a different distribution
    assert all(p > 0.05 for p in ks['p_values'])
    assert all(statistic < ks['critical_value'] for statistic in ks['ks_statistics'])

    overlap = cw.OverlapAnalyzer().calculate_overlap('traj', 'synthetic', 'list.txt')
    assert overlap.shape == (3, 3)
    assert overlap[0, 1] == pytest.approx(0.3173, abs=0.05)

    folder = cw.TrajectoryProcessor.slice_trajectories('traj', 'synthetic', 25.0, listfile='list.txt')
    assert len(np.loadtxt(os.path.join(folder, '0.traj'))) == 500
