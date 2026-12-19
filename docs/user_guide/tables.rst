Exporting forecast tables
=========================

Use ``fimx table`` to compare constraints from a saved forecast. Install the
CLI with ``pip install 'fimx[cli]'`` if you haven't already.

By default, the command prints a LaTeX table of marginalized errors. To compare
those against errors with all other parameters fixed, or report percentage
precision on parameters with nonzero fiducials, select the columns you need:

.. code-block:: console

   $ fimx table forecast.nc --parameters h --parameters bias \
       --cols fiducials --cols marginalized_errors --cols conditional_errors \
       --cols fractional_errors --format csv --significant-digits 3

Repeat ``--cols`` once per numeric column, in the order you want. Parameter names
always come first.

- ``fiducials``: The parameter values used for the forecast. Its CSV and JSON
  key is ``fiducial``, as in earlier releases.
- ``marginalized_errors``: Square roots of the covariance diagonal.
- ``conditional_errors``: Inverse square roots of the Fisher diagonal. These
  are the errors with all other parameters fixed and do not require a
  stored covariance.
- ``fractional_errors``: Marginalized errors divided by the absolute fiducial
  values and multiplied by 100. For a zero fiducial, the entry is blank in
  LaTeX and CSV and ``null`` in JSON.

Use ``--cols fiducials`` by itself to omit error columns. If you omit
``--cols``, ``--fiducials`` adds fiducials before marginalized errors.

Omit ``--significant-digits`` for full precision in CSV and JSON, or for two
significant digits in LaTeX. JSON values remain numbers after rounding.
With ``--significant-digits`` set, CSV values use scientific notation when their
magnitude is below ``1e-4`` or at least ``10`` to the number of significant digits;
for example, ``12345.6`` with three digits prints as ``1.23e+04``. Most parsers read
these directly.
Use ``-o constraints.csv`` to write to a file instead of printing to stdout.
