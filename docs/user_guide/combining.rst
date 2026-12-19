Combine independent forecasts
=============================

Two surveys can constrain the same cosmology and still have different
nuisance parameters. Keep the shared names identical and give survey-specific
parameters distinct names. The numbers here are illustrative.

.. doctest::

   >>> from fimx import combine, errors, matrix
   >>> A = matrix([[4, 1], [1, 2]], ["h", "bias_a"])
   >>> B = matrix([[3, -1], [-1, 2]], ["h", "bias_b"])
   >>> joint = combine(A, B)
   >>> joint.coords["row"].values.tolist()
   ['h', 'bias_a', 'bias_b']
   >>> round(joint.sel(row="h", col="h").item(), 2)
   7.0
   >>> round(errors(joint).sel(parameter="h").item(), 4)
   0.4082

``combine`` adds information on the union of the names. For instance,
Survey A contributes zero information on ``bias_b``. Plain xarray addition
instead aligns on the intersection by default, so it is not a substitute.

Add Fisher matrices only when their likelihoods are independent conditional
on the shared model parameters. If surveys reuse data, cover overlapping
modes with correlated noise, or are analyzed with cross-spectra, build the
joint likelihood or account for the cross-covariance first.
