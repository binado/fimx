Exporting forecast tables
=========================

Use ``fimx table`` to report marginalized standard deviations from a saved
forecast covariance. Install the CLI with ``pip install 'fimx[cli]'`` if
you haven't already.

By default, the command prints a LaTeX table with a parameter name and its
marginalized error. To export just two parameters in CSV, with their fiducial
values first and errors rounded to three significant digits, run:

.. code-block:: console

   $ fimx table forecast.nc --parameters h --parameters bias \
       --cols fiducials --cols sigma --format csv --significant-digits 3

Repeat ``--cols`` for each numeric column, in the order you want. The parameter
column always comes first. Use ``--cols fiducials`` by itself to omit errors;
this requires that the saved forecast contains fiducial values. The older
``--fiducials`` flag still adds them ahead of errors if you omit ``--cols``.

Omit ``--significant-digits`` for full precision in CSV and JSON, or for two
significant digits in LaTeX. JSON values remain numbers after rounding.
Use ``-o constraints.csv`` to write to a file instead of printing to stdout.
