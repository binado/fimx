# fimx

[![Tests](https://github.com/binado/fimx/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/binado/fimx/actions/workflows/test.yml)
[![Documentation](https://readthedocs.org/projects/fimx/badge/?version=latest)](https://fimx.readthedocs.io/en/latest/)

Fisher-matrix forecasts with named parameters. `fimx` uses NumPy for the
linear algebra and xarray to keep the parameter labels attached. Use it to
report uncertainties, combine independent forecasts, or make a Gaussian
corner plot.

## Installation

Python 3.12 or later:

```sh
uv add fimx
# or: pip install fimx
```

See the [installation guide](https://fimx.readthedocs.io/en/latest/getting_started/installation.html)
for the CLI, plotting, and file I/O extras.

## Quickstart

How much does an independent bias calibration improve the error on `h`?

```python
from fimx import combine, errors, gaussian_prior, matrix

F = matrix([[4, 1], [1, 2]], ["h", "bias"])
calibrated = combine(F, gaussian_prior({"bias": 0.5}))

for forecast in (F, calibrated):
    print(round(errors(forecast).sel(parameter="h").item(), 4))
# 0.5345
# 0.5108
```

See the [user guide](https://fimx.readthedocs.io/en/latest/user_guide/index.html)
for more examples and the [API reference](https://fimx.readthedocs.io/en/latest/reference/api.html)
for function signatures.

## License

MIT. See [LICENSE](LICENSE).
