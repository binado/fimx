Your first forecast
===================

Suppose your data constrain a parameter ``h`` and a nuisance parameter
``bias``. The off-diagonal entry means the two are not independent. Label
the rows and columns once, then use names throughout the calculation.

.. doctest::

   >>> from fimx import combine, errors, fix, gaussian_prior, matrix
   >>> F = matrix([[4, 1], [1, 2]], ["h", "bias"])
   >>> round(errors(F).sel(parameter="h").item(), 4)
   0.5345

That is the marginalized error: it allows the bias to vary. If you knew the
bias exactly, you would instead fix it:

.. doctest::

   >>> round(errors(fix(F, "bias")).sel(parameter="h").item(), 4)
   0.5

A finite calibration sits between those cases. Add independent Gaussian
information on the bias with a standard deviation of 0.5:

.. doctest::

   >>> calibrated = combine(F, gaussian_prior({"bias": 0.5}))
   >>> round(errors(calibrated).sel(parameter="h").item(), 4)
   0.5108

The prior adds information ``1 / 0.5**2 = 4`` to the bias diagonal. It
helps ``h`` indirectly because the two parameters are correlated.

Use ``errors(F)`` to report uncertainties and ``marginalize(F, "bias")``
to get a smaller Fisher matrix that retains the uncertainty in the bias.
Use ``fix`` only for a parameter you intend to hold constant.
