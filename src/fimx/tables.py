"""Tables of marginalized errors from stored forecast covariances."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray

from .arrays import _real_values
from .datasets import _display_labels, _stored_covariance

_LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _escape(text: str) -> str:
    """Escape LaTeX special characters in plain text."""
    return "".join(_LATEX_SPECIAL.get(char, char) for char in text)


def _marginalized_errors(
    forecast: xr.Dataset,
    parameters: Sequence[str] | None,
    fiducials: bool,
) -> tuple[list[str], list[str], NDArray[np.float64], NDArray[np.float64] | None]:
    """Return validated names, selection, marginalized errors, and fiducials.

    Returns ``(names, selected, sigma, fiducial_values)`` where ``names`` is
    the covariance order, ``selected`` the tabulation order, ``sigma`` the
    marginalized standard deviations ``sqrt(C_ii)``, and ``fiducial_values``
    the selected fiducials or ``None`` when not requested.
    """
    covariance, names, selected = _stored_covariance(forecast, parameters)
    sigma = np.sqrt(np.diag(covariance.sel(row=selected, col=selected).values))
    fiducial_values: NDArray[np.float64] | None = None
    if fiducials:
        if "fiducials" not in forecast.data_vars:
            raise ValueError("Dataset must contain a 'fiducials' variable.")
        reference = forecast["fiducials"]
        if reference.dims != ("row",):
            raise ValueError("Fiducial dimensions must be exactly ('row',).")
        fiducial_values = _real_values(reference.sel(row=selected).values)
    return names, selected, sigma, fiducial_values


def _table_columns(columns: Sequence[str] | None, fiducials: bool) -> list[str]:
    """Resolve the numeric columns, in output order."""
    if columns is None:
        return ["fiducials", "sigma"] if fiducials else ["sigma"]

    selected = list(columns)
    if not selected or any(name not in {"fiducials", "sigma"} for name in selected):
        raise ValueError("Columns must be selected from 'fiducials' and 'sigma'.")
    if len(set(selected)) != len(selected):
        raise ValueError("Table columns must be unique.")
    return selected


def _significant(value: float, digits: int) -> str:
    """Format a number with significant digits, using LaTeX for exponents."""
    text = f"{value:#.{digits}g}"
    mantissa, _, exponent = text.partition("e")
    mantissa = mantissa.removesuffix(".")
    if not exponent:
        return mantissa
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def latex_table(
    forecast: xr.Dataset,
    *,
    parameters: Sequence[str] | None = None,
    parameter_labels: Mapping[str, str] | None = None,
    significant_digits: int = 2,
    fiducials: bool = False,
    columns: Sequence[str] | None = None,
) -> str:
    r"""Build a LaTeX table of marginalized errors from a stored covariance.

    Parameters
    ----------
    forecast : xarray.Dataset
        Dataset containing a finite, symmetric, positive semidefinite
        ``covariance`` on ``('row', 'col')`` with positive variances.
    parameters : sequence of str, optional
        Unique parameters to tabulate, in order. Defaults to covariance order.
        Selection does not condition on omitted parameters.
    parameter_labels : mapping of str to str, optional
        Display labels overriding the Dataset's optional ``labels`` on ``row``.
        Labels are unique LaTeX math strings without enclosing ``$``.
        Parameters without a display label use their escaped plain names.
    significant_digits : int, default 2
        Positive number of significant digits for every number. Trailing zeros
        are kept; values needing exponents render as ``$1.2\times10^{-4}$``.
    fiducials : bool, default False
        Add a ``Fiducial`` column from the Dataset's ``fiducials`` variable.
    columns : sequence of str, optional
        Numeric columns to include in order: ``"fiducials"`` and/or ``"sigma"``.
        Overrides ``fiducials`` when supplied. The parameter column is always first.

    Returns
    -------
    str
        LaTeX ``tabular`` with one row per parameter. The ``sigma`` column reports
        marginalized errors :math:`\sigma_i = \sqrt{C_{ii}}`.

    Raises
    ------
    TypeError
        If forecast or parameter_labels has an incorrect type.
    ValueError
        If covariance, labels, parameter selection, ``significant_digits``, or
        requested columns or fiducials are invalid or missing.
    KeyError
        If a selected parameter is absent.
    numpy.linalg.LinAlgError
        If covariance is not positive semidefinite or has nonpositive variances.
    ImportError
        If Jinja2 is unavailable; install ``fimx[tables]``.
    """
    if (
        isinstance(significant_digits, bool)
        or not isinstance(significant_digits, int)
        or significant_digits < 1
    ):
        raise ValueError("significant_digits must be a positive integer.")
    selected_columns = _table_columns(columns, fiducials)
    names, selected, sigma, values = _marginalized_errors(
        forecast, parameters, "fiducials" in selected_columns
    )
    display = _display_labels(forecast, names, selected, parameter_labels)
    data: dict[str, list[str]] = {
        "Parameter": [
            f"${display[n]}$" if n in display else _escape(n) for n in selected
        ]
    }
    for column in selected_columns:
        if column == "sigma":
            data[r"$\sigma$"] = [_significant(v, significant_digits) for v in sigma]
        elif values is not None:
            data["Fiducial"] = [_significant(v, significant_digits) for v in values]
    frame = pd.DataFrame(data)
    try:
        return frame.to_latex(index=False, escape=False)
    except ImportError as exc:
        raise ImportError(
            "LaTeX tables require Jinja2. Install it with uv add 'fimx[tables]'."
        ) from exc
