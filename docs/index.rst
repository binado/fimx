fimx
====

A Fisher matrix tells you which combinations of parameters an experiment can
measure. ``fimx`` keeps the parameter names attached, so you can ask for the
error on ``h`` without remembering which row it lives in.

.. code-block:: python

   from fimx import errors, matrix

   F = matrix([[4, 1], [1, 2]], ["h", "bias"])
   print(errors(F).sel(parameter="h").item())  # 0.5345...

The inputs and outputs are ordinary xarray arrays. NumPy does the linear
algebra; xarray carries the labels.

Where to start
--------------

- :doc:`getting_started/quickstart` builds a two-parameter forecast and adds a prior.
- :doc:`user_guide/combining` shows how to add independent forecasts with different parameters.
- :doc:`user_guide/plotting` turns a Fisher forecast into a Gaussian corner plot.
- :doc:`reference/api` lists the public functions.

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started/index
   user_guide/index
   reference/index
