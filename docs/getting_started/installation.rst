Installation
============

``fimx`` requires Python 3.12 or later. Install the core package with
``pip install fimx``, or add it to a uv project with ``uv add fimx``.

The core package is enough for the :doc:`quickstart`. Install extras only
when you need them:

- ``fimx[plotting]`` for GetDist corner plots and Matplotlib figures.
- ``fimx[io]`` for NetCDF4 files through h5netcdf.
- ``fimx[cli]`` for the command line, including file I/O and tables.
- ``fimx[tables]`` for LaTeX tables from Python.

Quote extras in your shell, for example ``uv add 'fimx[plotting]'``.
