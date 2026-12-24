# Configuration file for the Sphinx documentation builder.
#
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys

sys.path.insert(0, os.path.abspath('..'))

# Importing cowboe imports matplotlib; no display is available when building.
os.environ.setdefault('MPLBACKEND', 'Agg')

_version = {}
with open(os.path.join(os.path.dirname(__file__), '..', 'cowboe', 'version.py'), encoding='utf-8') as f:
    exec(f.read(), _version)

project = 'COWBOE'
copyright = '2023, Naveen Vasudevan, Li Xi'
author = 'Naveen Vasudevan, Li Xi'
release = _version['__version__']
version = release

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'sphinx_design',
    'sphinx_copybutton',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

autodoc_member_order = 'bysource'
napoleon_google_docstring = True
napoleon_numpy_docstring = True

html_theme = 'furo'
html_title = 'COWBOE'
html_static_path = ['_static']
html_theme_options = {
    'source_repository': 'https://github.com/kuroonai/cowboe/',
    'source_branch': 'master',
    'source_directory': 'docs/',
}
