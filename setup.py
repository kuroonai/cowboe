from os import path

from setuptools import setup

this_directory = path.abspath(path.dirname(__file__))

with open(path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

# Read the version without importing the package, so that building does not
# require the run time dependencies to be installed first.
version = {}
with open(path.join(this_directory, 'cowboe', 'version.py'), encoding='utf-8') as f:
    exec(f.read(), version)

setup(
    name='cowboe',
    version=version['__version__'],
    description='Construction Of Windows Based On free Energy',
    license="GNU General Public License v3.0",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author='Naveen Vasudevan, Li Xi',
    author_email='naveenovan@gmail.com, xili@mcmaster.ca',
    url="https://github.com/kuroonai/cowboe",
    packages=['cowboe'],
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Operating System :: OS Independent",
        "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)",
    ],
    install_requires=[
        'matplotlib>=3.2',
        'numpy',
        'seaborn>=0.11',
        'pillow',
        'scipy',
        'pandas',
    ],
    extras_require={'test': ['pytest']},
    python_requires='>=3.8',
)
