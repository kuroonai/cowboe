import os
import shutil

import matplotlib

matplotlib.use('Agg')

import pytest

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples')


@pytest.fixture
def examples():
    """Path of the examples folder shipped with the repository."""
    return EXAMPLES


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """
    Empty working directory holding copies of the small example PMF files.
    The functions write their output to the current directory, so every test
    runs in its own folder.
    """
    for name in ('test_pmf.txt', 'benchmark.txt', '3.txt'):
        shutil.copy(os.path.join(EXAMPLES, name), tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path
