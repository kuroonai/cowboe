"""Wrapper around Grossfield's WHAM for building a PMF from trajectories."""

import os
import random
import shutil
import subprocess

from ._utils import legacy_arguments, require
from .settings import SETTINGS

__all__ = ['cowboe_wham']


def cowboe_wham(location=None, name="cowboe_pmf_output.txt", mc_trials=None, hist_min=None,
                hist_max=None, num_bins=None, tol=None, temp=None, numpad=None,
                metadatafile=None, **legacy):
    """
    WHAM wrapper for PMF generation using trajectory files. The user must have
    wham installed in the system path.

    Grossfield, Alan, "WHAM: the weighted histogram analysis method",
    version 2.0.10, http://membrane.urmc.rochester.edu/wordpress/?page_id=126

    Arguments left out take their value from ``SETTINGS['wham']``.

    Args:
        location (str): Folder with the trajectory files and the metadata file.
        name (str): Name for the free energy file.
        mc_trials (int): Number of Monte Carlo trials (for bootstrapping). 0 if
            no bootstrapping error analysis is required. (Before 1.2: ``MCtrials``.)
        hist_min (float): Minimum value for the histogram.
        hist_max (float): Maximum value for the histogram.
        num_bins (int): Total number of bins.
        tol (float): Convergence tolerance.
        temp (float): Temperature at which the simulation was done.
        numpad (int): Numpad value for the wham calculation, 0 for an aperiodic PMF.
        metadatafile (str): Name of the metadata file.

    Returns:
        str: Path of the free energy file, copied to the current directory.

    Raises:
        FileNotFoundError: wham is not in the system path.
        RuntimeError: wham failed or did not write the free energy file.
    """
    args = legacy_arguments('cowboe_wham', legacy, {'MCtrials': 'mc_trials'}, {'mc_trials': mc_trials})
    mc_trials = 0 if args['mc_trials'] is None else args['mc_trials']
    require('cowboe_wham', location=location)

    defaults = SETTINGS["wham"]

    def setting(value, key):
        return defaults[key] if value is None else value

    loc = os.path.abspath(location)
    current = os.getcwd()

    wham = shutil.which('wham')
    if wham is None:
        raise FileNotFoundError("The 'wham' executable was not found in the system path. "
                                "It is available at http://membrane.urmc.rochester.edu/wordpress/?page_id=126")

    command = [wham,
               '%.4f' % setting(hist_min, 'hist_min'), '%.4f' % setting(hist_max, 'hist_max'),
               '%d' % setting(num_bins, 'num_bins'), '%.6f' % setting(tol, 'tol'),
               '%.4f' % setting(temp, 'temp'), '%d' % setting(numpad, 'numpad'),
               str(setting(metadatafile, 'metadatafile')), str(name),
               '%d' % mc_trials, '%d' % random.randint(9999, 10000000)]

    print("\nCalling WHAM for PMF generation using trajectory files.\n\ncite:\n"
          "Grossfield, Alan, \"WHAM: the weighted histogram analysis method\",\n"
          "version 2.0.10, http://membrane.urmc.rochester.edu/wordpress/?page_id=126")
    print('\nUsing: wham %s\n' % ' '.join(command[1:]))

    output = os.path.join(loc, 'wham_output.txt')
    with open(output, 'w') as whamlog:
        result = subprocess.run(command, cwd=loc, stdout=whamlog, stderr=subprocess.STDOUT)

    pmf_file = os.path.join(loc, name)
    if result.returncode != 0 or not os.path.isfile(pmf_file):
        raise RuntimeError("wham did not produce '{}' (exit code {}). See {} for its output.".format(
            name, result.returncode, output))

    print('\nPMF calculation done!\n\ncopying PMF file to the current directory.')
    if os.path.abspath(current) != loc:
        shutil.copy(pmf_file, current)

    return os.path.join(current, name)
