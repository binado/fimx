Python API
==========

The operations below accept labeled xarray objects. Matrices use dimensions
``("row", "col")`` with identical ordered coordinates. Constructors check
the shape, names, and symmetry; they do not require a positive-definite
matrix. The default Cholesky inversion does.

.. automodule:: fimx
   :members:
   :imported-members:
