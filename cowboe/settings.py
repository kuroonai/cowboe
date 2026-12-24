"""
Settings shared by every part of cowboe.

``SETTINGS`` holds two sections, ``'common'`` and ``'wham'``. Change values
with :func:`update_settings` or by editing the dictionaries directly; the
change applies to everything called afterwards.

``cowboe_settings`` and ``wham_settings`` are views of the same two sections
that also accept the key names used before version 1.2 (for example
``'param B'`` for ``'param_B'``).
"""

from collections.abc import MutableMapping

__all__ = ['SETTINGS', 'update_settings', 'settings_update', 'cowboe_settings', 'wham_settings']

SETTINGS = {
    "common": {
        # Axis labels
        "PMF_unit": 'PMF (kcal / mol)',
        "reaction_coordinate_unit": r"$\xi$ - reaction coordinate ($\AA$)",

        # Test PMF processing
        "polynomial_fit_order": 12,
        "datapoints": 10**5,

        # Window construction
        "param_B": 2.0,
        "equal_sampling": True,

        # The conventional scheme the new windows are compared with. These
        # describe the system the method was developed on: change them for yours.
        "conventional_force_constant": 7,
        "conventional_window_width": 0.5,
        "conventional_window_count": 24,
        "conv_min_first_window": 2.5,
        "conv_min_last_window": 14.5,

        # Nelder-Mead coefficients: reflection, expansion, contraction, shrink
        "NM_alpha": 1,
        "NM_gamma": 2,
        "NM_beta": 0.5,
        "NM_delta": 0.5,

        # Kolmogorov-Smirnov critical value coefficient (1.36 for a level of 0.05)
        "KS_coefficient_D": 1.36,

        # Figures
        "fig_extension": 'jpg',
        "fill_color": 'r',
        "error_bar": False,
        "error_every": 3,
        "markers": ['^', '|', 'v', '*', 'x', 's', '2', 'D', 'o', 'p'],
        "colors": ['b', 'g', 'r', 'k', 'c', 'y', 'darkorange', 'darkviolet', 'saddlebrown', 'slategray'],
        "linestyles": ['-', '--', '-.', ':'],
        "mark_every": 3,
        "marker_size": 10,
        # Axis limits for the PMF and gradient plots as (min, max), e.g. (2, 16).
        # None lets matplotlib choose them from the data. Change at run time with
        #   update_settings('common', {'xlim': (2, 16), 'ylim': (-0.5, 16)})
        "xlim": None,
        "ylim": None,
    },
    "wham": {
        "metadatafile": 'list.txt',
        "hist_min": 2.0,
        "hist_max": 14.5,
        "num_bins": 100,
        "tol": 0.0001,
        "temp": 300.0,
        "numpad": 0,
    },
}

# Key names used before version 1.2 -> current names
_LEGACY_KEYS = {
    "PMF unit": "PMF_unit",
    "reaction coordinate unit": "reaction_coordinate_unit",
    "polynomial fit order": "polynomial_fit_order",
    "param B": "param_B",
    "Number of datapoints": "datapoints",
    "conventional force constant": "conventional_force_constant",
    "conventional window width": "conventional_window_width",
    "conventional no of windows": "conventional_window_count",
    "conv. min of 1st window": "conv_min_first_window",
    "conv. min of last window": "conv_min_last_window",
    "fill colour": "fill_color",
    "error every": "error_every",
    "error bar": "error_bar",
    "fig extension": "fig_extension",
    "KS coefficent D": "KS_coefficient_D",
    "mark every": "mark_every",
    "marker size": "marker_size",
}


class _SettingsView(MutableMapping):
    """A settings section that also answers to the pre-1.2 key names."""

    def __init__(self, section):
        self._section = section

    @staticmethod
    def _key(key):
        return _LEGACY_KEYS.get(key, key)

    def __getitem__(self, key):
        return self._section[self._key(key)]

    def __setitem__(self, key, value):
        self._section[self._key(key)] = value

    def __delitem__(self, key):
        del self._section[self._key(key)]

    def __iter__(self):
        return iter(self._section)

    def __len__(self):
        return len(self._section)

    def __contains__(self, key):
        return self._key(key) in self._section

    def __repr__(self):
        return repr(self._section)


cowboe_settings = _SettingsView(SETTINGS["common"])
wham_settings = _SettingsView(SETTINGS["wham"])


def update_settings(section, new_settings):
    """
    Update one section of the settings.

    Args:
        section (str): ``'common'`` or ``'wham'``.
        new_settings (dict): Values to change. Unknown keys are rejected, so a
            misspelled name cannot be silently ignored.

    Returns:
        dict: The updated section.

    Example::

        update_settings('common', {'param_B': 2.5, 'xlim': (2, 16)})
        update_settings('wham', {'temp': 298.0})
    """
    if section not in SETTINGS:
        raise ValueError("Unknown settings section: {!r}. Use one of {}.".format(section, sorted(SETTINGS)))

    translated = {_LEGACY_KEYS.get(key, key): value for key, value in new_settings.items()}
    unknown = sorted(key for key in translated if key not in SETTINGS[section])
    if unknown:
        raise KeyError("Unknown {} setting(s): {}. Known settings: {}".format(
            section, ', '.join(unknown), ', '.join(sorted(SETTINGS[section]))))

    SETTINGS[section].update(translated)
    return SETTINGS[section]


def settings_update():
    """
    Prints the current settings and how to change them.

    The axis limits of the PMF and gradient plots are the 'xlim' and 'ylim'
    settings. Each is None (matplotlib chooses the range from the data, the
    default) or a (min, max) tuple::

        update_settings('common', {'xlim': (2, 16), 'ylim': (-0.5, 16)})  # fixed axes
        update_settings('common', {'xlim': None, 'ylim': None})           # automatic

    Returns:
        None
    """
    def listing(section):
        return '\n'.join('\t{!r}: {!r}'.format(key, value) for key, value in section.items())

    print("\nTo change settings for the current session use update_settings, e.g.\n\n"
          "\tupdate_settings('common', {'param_B': 2.0001})\n"
          "\tupdate_settings('wham', {'temp': 298.0})\n\n"
          "The axis limits of the PMF and gradient plots are 'xlim' and 'ylim': None lets matplotlib choose,\n"
          "a (min, max) tuple fixes them, e.g. update_settings('common', {'xlim': (2, 16), 'ylim': (-0.5, 16)})\n\n"
          "cowboe_settings and wham_settings are the same two sections and also accept\n"
          "the key names used before version 1.2, e.g. cowboe_settings.update({'param B': 2.0001})\n\n"
          "Current values:\n\n"
          "SETTINGS['common'] (cowboe_settings) =\n" + listing(SETTINGS["common"]) + "\n\n"
          "SETTINGS['wham'] (wham_settings) =\n" + listing(SETTINGS["wham"]) + "\n\n"
          "To change a default permanently, put the update_settings calls at the top of your\n"
          "own script, or edit SETTINGS in " + __file__)

    return None
