"""
Regression tests built on the example data: the test PMF, the benchmark PMF
and the PMF of point '3' (A=3.5, B=2.0, V=0.8) from the examples folder.
"""
import os
import shutil
import sys
import warnings

import numpy as np
import pytest

import cowboe as cw

warnings.filterwarnings('ignore')


def make_trajectories(folder, centres=(3.0, 3.5, 4.0), samples=2000, seed=1):
    """Small synthetic umbrella sampling trajectories and their metadata file."""
    rng = np.random.default_rng(seed)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'list.txt'), 'w') as listfile:
        for i, centre in enumerate(centres):
            data = np.c_[np.arange(samples) * 500, rng.normal(centre, 0.25, samples)]
            np.savetxt(os.path.join(folder, '%d.traj' % i), data, fmt='%d %.6f')
            listfile.write('%d.traj %.4f 7.0 300\n' % (i, centre))
    return folder


def test_public_api():
    assert cw.__version__
    for name in cw.__all__:
        assert hasattr(cw, name), name
    assert callable(cw.cowboe)


def test_window_construction_matches_example(workdir, examples):
    """A=3.5, B=2.0, V=0.8 must reproduce the 14 windows used for point '3'."""
    cw.pmftopoints(location='.', testpmf='test_pmf.txt', order=12)
    assert os.path.isfile('variables.pkl')

    cw.cowboe(A=3.5, B=2.0, V=0.8, sc=8, name='point3', subtype='100mc',
              location='.', equal_sampling=True)

    assert os.getcwd() == str(workdir)
    assert sys.stdout is not None and not getattr(sys.stdout, 'closed', False)

    result = np.loadtxt(os.path.join('point3', 'A=3.5_B=2.0_V=0.8.txt'))
    assert result.shape == (14, 5)

    left, middle, right, force, sampling = result.T
    assert left[0] == pytest.approx(2.5)
    assert right[-1] == pytest.approx(14.5)
    np.testing.assert_allclose(left[1:], right[:-1])
    np.testing.assert_allclose(middle, (left + right) / 2)
    # K = 2V / (w/2)^2
    np.testing.assert_allclose(force, 2 * 0.8 / ((right - left) / 2) ** 2)
    # equal sampling of the conventional budget: 12/13 * 24 windows * 8 ns
    np.testing.assert_allclose(sampling, (12 / 13) * 24 * 8 / 14)

    # the metadata file of the example run was written from these windows
    reference = np.loadtxt(os.path.join(examples, '3', 'list.txt'), usecols=(1, 2))
    np.testing.assert_allclose(middle, reference[:, 0], rtol=1e-6)
    np.testing.assert_allclose(force, reference[:, 1], rtol=1e-6)


def test_cowboe_restores_state_on_error(workdir):
    stdout = sys.stdout
    with pytest.raises(Exception):
        cw.cowboe(A=3.5, B=2.0, V=0.8, sc=8, name='broken', subtype='x',
                  location='does-not-exist')
    assert sys.stdout is stdout
    assert os.getcwd() == str(workdir)


def test_pmftopoints_warns_on_mismatched_range(workdir):
    data = np.loadtxt('test_pmf.txt')
    data[:, 0] += 20.0
    np.savetxt('shifted.txt', data, fmt='%.6f', delimiter='\t')
    with pytest.warns(UserWarning, match='conv. min of 1st window'):
        cw.pmftopoints(location='.', testpmf='shifted.txt', order=12)


def test_cowboefit(workdir):
    result = cw.cowboefit(test='3.txt', bench='benchmark.txt', frommin=False)
    assert result['absolute maximum deviation'] == pytest.approx(4.7587)
    assert result['maximum position'] == pytest.approx(10.1875)
    assert result['absolute integral error'] == pytest.approx(43.9045)
    assert result['Normalized area'] == pytest.approx(3.6972)

    result = cw.cowboefit(test='3.txt', bench='benchmark.txt', frommin=True)
    assert result['absolute integral error'] == pytest.approx(43.2085)

    same = cw.cowboefit(test='benchmark.txt', bench='benchmark.txt', frommin=False)
    assert same['absolute maximum deviation'] == 0.0


def test_nelder_mead_moves(workdir):
    A, V, fit = [2.0, 2.9, 3.5], [0.75, 0.87, 0.80], [1.9834, 1.3844, 4.7587]
    expected = {'reflection': [1.6571, 0.82],
                'expansion': [1.1403, 0.83],
                'in_contract': [2.9033, 0.805],
                'out_contract': [1.9977, 0.815],
                'shrink_worst': [3.1859, 0.835],
                'shrink_other': [2.4083, 0.81]}

    moves = cw.cowboeNM(A=A, V=V, fit=fit)
    assert list(moves) == list(expected)
    for move, point in expected.items():
        assert moves[move] == pytest.approx(point)

    restricted = cw.cowboeRNM(A=A, V=V, fit=fit)
    assert 'expansion' not in restricted
    for move, point in restricted.items():
        assert point == pytest.approx(expected[move])


def test_progress_and_nmprogress(workdir):
    history = np.array([[[2.0, 0.75, 1.9943], [2.9, 0.87, 1.8232], [3.5, 0.80, 4.7636]],
                        [[2.0, 0.75, 1.9943], [2.9, 0.87, 1.8232], [1.6571, 0.82, 0.9899]]])
    cw.progressfile(points=history)
    np.testing.assert_allclose(np.loadtxt('progress.txt').reshape(2, 3, 3), history)

    cw.NMprogress(progressfile='progress.txt')
    assert os.getcwd() == str(workdir)
    folders = [f for f in os.listdir('.') if f.startswith('cowboe_NM_steps_')]
    assert len(folders) == 1
    assert 'cowboe_NM_steps_FPS_1.gif' in os.listdir(folders[0])


def test_pmf_plots(workdir):
    cw.cowboe_pmfplot(pmf='benchmark.txt', name='benchmark')
    assert os.path.isfile('benchmark.jpg')

    cw.pmfcompare(pmfs=['benchmark.txt', '3.txt'], name='compare', splices=[8, 10])
    assert os.path.isfile('compare.jpg')

    # the two files have a different number of rows
    assert len(np.loadtxt('benchmark.txt')) != len(np.loadtxt('3.txt'))
    cw.pmfdiff(pmf1='benchmark.txt', pmf2='3.txt', name='difference')
    assert os.path.isfile('difference.jpg') and os.path.isfile('Diff-difference.jpg')


def test_axis_limit_settings(workdir, monkeypatch):
    monkeypatch.setitem(cw.cowboe_settings, 'xlim', (2, 16))
    monkeypatch.setitem(cw.cowboe_settings, 'ylim', (-0.5, 16))
    cw.pmfcompare(pmfs=['benchmark.txt', '3.txt'], name='limits', splices=[8, 10])
    assert os.path.isfile('limits.jpg')


def test_trajectory_tools(workdir):
    make_trajectories('traj')

    cw.cowboeKS(location='traj', listfile='list.txt', percentage=85)
    assert os.path.isfile(os.path.join('traj', 'KS-statistics.jpg'))

    cw.cowboe_OVL(location='traj', listfile='list.txt', name='synthetic', distplot=True)
    overlap = np.loadtxt('OVL-synthetic.txt')
    assert overlap.shape == (3, 3)
    np.testing.assert_allclose(np.diag(overlap), 1.0)
    np.testing.assert_allclose(overlap, overlap.T)
    # neighbouring windows: two normal distributions one width apart, sd 0.25
    assert overlap[0, 1] == pytest.approx(0.3173, abs=0.05)
    assert overlap[0, 2] == 0.0

    cw.cowboe_trajcut(location='traj', listfile='list.txt', name='synthetic',
                      percentage=50.0, start=0)
    cut = os.path.join('traj', 'synthetic_50.0_percentage_0')
    assert len(np.loadtxt(os.path.join(cut, '0.traj'))) == 1000
    assert os.path.isfile(os.path.join(cut, 'list.txt'))


@pytest.mark.skipif(shutil.which('wham') is not None, reason='wham is installed')
def test_wham_missing_is_reported(workdir):
    make_trajectories('traj')
    with pytest.raises(FileNotFoundError, match='wham'):
        cw.cowboe_wham(name='out.txt', location='traj', metadatafile='list.txt')
    assert os.getcwd() == str(workdir)


def test_settings_update(capsys):
    cw.settings_update()
    assert 'cowboe_settings' in capsys.readouterr().out
