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


class _ArrayUnpickler(pickle.Unpickler):
    """Unpickler that only rebuilds numpy arrays and numpy scalars."""

    _ALLOWED = {
        ('numpy', 'ndarray'), ('numpy', 'dtype'),
        ('numpy.core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'),
        ('numpy._core.multiarray', '_reconstruct'), ('numpy._core.multiarray', 'scalar'),
        # arrays written with pickle protocol 5
        ('numpy.core.numeric', '_frombuffer'), ('numpy._core.numeric', '_frombuffer'),
    }

    def find_class(self, module, name):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(
                "variables.pkl may only contain numpy arrays, but it refers to {}.{}. "
                "Recreate the file with pmf_to_points().".format(module, name))
        return super().find_class(module, name)


class FileHandler:
    """Reading and writing of the files cowboe works with."""

    @staticmethod
    def ensure_directory(directory):
        """Create ``directory`` if needed and return its absolute path."""
        directory = os.path.abspath(directory)
        os.makedirs(directory, exist_ok=True)
        return directory

    VARIABLES_FILE = 'variables.npz'
    _VARIABLES = ('x', 'y', 'extremes', 'extreme_values', 'crest', 'trough')

    @classmethod
    def save_variables(cls, location, **arrays):
        """
        Save the output of pmf_to_points (``x``, ``y``, ``extremes``,
        ``extreme_values``, ``crest`` and ``trough``) as ``variables.npz`` in
        ``location``. The file holds plain arrays only.

        Returns:
            str: Path of the file.
        """
        path = os.path.join(location, cls.VARIABLES_FILE)
        np.savez(path, **{name: np.asarray(arrays[name]) for name in cls._VARIABLES})
        return path

    @classmethod
    def load_variables(cls, location):
        """
        Load the output of pmf_to_points from ``location``.

        Reads ``variables.npz``. A ``variables.pkl`` written by a version
        before 1.2 is still read, through an unpickler that accepts numpy
        arrays and nothing else, so that a file from an untrusted source
        cannot run code.

        Returns:
            dict: ``x``, ``y``, ``extremes``, ``extreme_values``, ``crest`` and ``trough``.
        """
        path = os.path.join(location, cls.VARIABLES_FILE)
        if os.path.isfile(path):
            with np.load(path, allow_pickle=False) as data:
                return {name: data[name] for name in cls._VARIABLES}

        old = os.path.join(location, 'variables.pkl')
        if os.path.isfile(old):
            with open(old, 'rb') as f:
                values = _ArrayUnpickler(f).load()
            return {name: np.asarray(value) for name, value in zip(cls._VARIABLES, values)}

        raise FileNotFoundError("No {} in {}. Run pmf_to_points(location=..., test_pmf=...) first.".format(
            cls.VARIABLES_FILE, location))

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
