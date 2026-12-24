"""File handling and small helpers shared by the cowboe modules."""

import functools
import glob
import os
import pickle
import warnings

import numpy as np

__all__ = ['FileHandler']

# np.trapz was renamed to np.trapezoid in numpy 2.0 and later removed
trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')


class FileHandler:
    """Reading and writing of the files cowboe works with."""

    @staticmethod
    def ensure_directory(directory):
        """Create ``directory`` if needed and return its absolute path."""
        directory = os.path.abspath(directory)
        os.makedirs(directory, exist_ok=True)
        return directory

    @staticmethod
    def save_pickle(file_path, data):
        """Pickle ``data`` to ``file_path``."""
        with open(file_path, 'wb') as f:
            pickle.dump(data, f, protocol=-1)

    @staticmethod
    def load_pickle(file_path):
        """Load a pickled object from ``file_path``."""
        with open(file_path, 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def load_pmf(file_path):
        """Load a PMF file (WHAM free energy output) as an array."""
        return np.loadtxt(file_path)

    @staticmethod
    def trajectory_files(location):
        """Names of the ``.traj`` files in ``location``, sorted."""
        return sorted(os.path.basename(f) for f in glob.glob(os.path.join(location, '*.traj')))

    @staticmethod
    def read_listfile(location, listfile):
        """
        Trajectory file names from a metadata (list) file, in window order.
        The first word of every non-empty line is the file name.
        """
        with open(os.path.join(location, listfile)) as f:
            return [line.split()[0] for line in f if line.strip()]

    @staticmethod
    def load_coordinate(location, trajfile):
        """Reaction coordinate values (second column) of a trajectory file."""
        return np.loadtxt(os.path.join(location, trajfile))[:, 1]


def restore_cwd(func):
    """Return to the starting working directory when ``func`` returns or fails."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        cwd = os.getcwd()
        try:
            return func(*args, **kwargs)
        finally:
            os.chdir(cwd)
    return wrapper


def legacy_arguments(function_name, kwargs, renames, values):
    """
    Merge keyword arguments given under their pre-1.2 names into ``values``.

    Args:
        function_name (str): Used in error messages.
        kwargs (dict): Extra keyword arguments the function received.
        renames (dict): Old name -> current name.
        values (dict): Current name -> value passed under the current name
            (None when not passed).

    Returns:
        dict: ``values`` completed with the arguments given under old names.
    """
    for old, value in kwargs.items():
        if old not in renames:
            raise TypeError("{}() got an unexpected keyword argument {!r}".format(function_name, old))
        new = renames[old]
        if values.get(new) is not None:
            raise TypeError("{}() got both {!r} and its older name {!r}".format(function_name, new, old))
        values[new] = value
    return values


def require(function_name, **values):
    """Raise the usual TypeError for required arguments that are missing."""
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise TypeError("{}() missing required argument(s): {}".format(function_name, ', '.join(missing)))


def quiet_show(plt):
    """plt.show() without the warning non-interactive backends give."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        plt.show()
