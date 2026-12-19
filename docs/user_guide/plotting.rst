Plot two forecasts
==================

A Fisher matrix sets the width and orientation of a local Gaussian forecast.
It does not store the center. Use ``dataset`` to bundle each forecast with
the fiducial parameter values before plotting. This example uses the same
center for both surveys, so the change in the contours is entirely about
precision.

Install the ``plotting`` extra to run the example.

.. plot::
   :include-source:
   :alt: Corner plot comparing the broader first-survey contours with the tighter joint forecast.

   from fimx import combine, dataset, matrix, plot

   first = matrix([[4, 1], [1, 2]], ["h", "bias"])
   second = matrix([[3, -1], [-1, 2]], ["h", "bias"])
   fiducials = {"fiducials": [0.7, 1.5]}

   fig = plot({
       "First survey": dataset(first, fiducials),
       "Independent combination": dataset(combine(first, second), fiducials),
   })

To save the figure outside the documentation build, call
``fig.savefig("constraints.pdf")``.

The plot is analytic; it does not draw posterior samples. If you plot only a
subset of parameters, ``plot`` marginalizes the rest by default.
