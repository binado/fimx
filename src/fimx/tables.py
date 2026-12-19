"""Tables of constraints from stored forecasts."""

from collections.abc import Mapping, Sequence
from enum import Enum

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray

from .arrays import _labels, _real_values, _validate_matrix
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


class _TableColumn(str, Enum):
    """Select a numeric column for a forecast table."""

    FIDUCIALS = "fiducials"
    MARGINALIZED = "marginalized_errors"
    FRACTIONAL = "fractional_errors"
    CONDITIONAL = "conditional_errors"


def _table_columns(
    columns: Sequence[str] | None, fiducials: bool
) -> list[_TableColumn]:
    """Resolve the numeric columns in output order."""
    if columns is None:
        defaults = [_TableColumn.MARGINALIZED]
        return [_TableColumn.FIDUCIALS, *defaults] if fiducials else defaults
    try:
        selected = [_TableColumn(name) for name in columns]
    except ValueError as exc:
        choices = ", ".join(column.value for column in _TableColumn)
        raise ValueError(f"Columns must be selected from {choices}.") from exc
    if not selected:
        raise ValueError("Select at least one numeric column.")
    if len(set(selected)) != len(selected):
        raise ValueError("Table columns must be unique.")
    return selected


def _select_parameters(names: list[str], parameters: Sequence[str] | None) -> list[str]:
    """Return the requested parameters in display order, defaulting to all names."""
    selected = names if parameters is None else _labels(parameters, name="parameters")
    for name in selected:
        if name not in names:
            raise KeyError(name)
    return selected


def _fisher_selection(
    forecast: xr.Dataset, parameters: Sequence[str] | None
) -> tuple[xr.DataArray, list[str], list[str]]:
    """Validate the stored Fisher matrix and select parameters by name."""
    if "fisher" not in forecast.data_vars:
        raise ValueError("Dataset must contain a 'fisher' variable.")
    fisher, names = _validate_matrix(forecast["fisher"])
    return fisher, names, _select_parameters(names, parameters)


def _table_data(
    forecast: xr.Dataset,
    parameters: Sequence[str] | None,
    columns: Sequence[_TableColumn],
) -> tuple[list[str], list[str], dict[_TableColumn, NDArray[np.float64]]]:
    """Resolve parameters and compute only the requested numeric columns."""
    if not isinstance(forecast, xr.Dataset):
        raise TypeError("Table inputs must be xarray.Dataset objects.")

    needs_errors = any(
        column in columns
        for column in (_TableColumn.MARGINALIZED, _TableColumn.FRACTIONAL)
    )
    data: dict[_TableColumn, NDArray[np.float64]] = {}
    fisher = None
    marginal = None
    if needs_errors:
        covariance, names, selected = _stored_covariance(forecast, parameters)
        marginal = np.sqrt(np.diag(covariance.sel(row=selected, col=selected).values))
    elif _TableColumn.CONDITIONAL in columns or "covariance" not in forecast.data_vars:
        fisher, names, selected = _fisher_selection(forecast, parameters)
    else:
        # Names only: skip the positive semidefinite check, which fiducials do not need.
        _, names = _validate_matrix(forecast["covariance"])
        selected = _select_parameters(names, parameters)

    fiducials = None
    if _TableColumn.FIDUCIALS in columns or _TableColumn.FRACTIONAL in columns:
        if "fiducials" not in forecast.data_vars:
            raise ValueError("Dataset must contain a 'fiducials' variable.")
        reference = forecast["fiducials"]
        if reference.dims != ("row",):
            raise ValueError("Fiducial dimensions must be exactly ('row',).")
        fiducials = _real_values(reference.sel(row=selected).values)

    for column in columns:
        if column is _TableColumn.MARGINALIZED and marginal is not None:
            data[column] = marginal
        elif column is _TableColumn.FIDUCIALS and fiducials is not None:
            data[column] = fiducials
        elif (
            column is _TableColumn.FRACTIONAL
            and marginal is not None
            and fiducials is not None
        ):
            absolute = np.abs(fiducials)
            percent = np.full_like(marginal, np.nan)
            with np.errstate(over="ignore"):
                np.divide(marginal, absolute, out=percent, where=absolute != 0)
                percent *= 100
            if np.any(np.isinf(percent)):
                raise ValueError(
                    "Fractional errors exceed the supported numeric range."
                )
            data[column] = percent
        elif column is _TableColumn.CONDITIONAL:
            if fisher is None:
                fisher, _, _ = _fisher_selection(forecast, selected)
            diagonal = np.diag(fisher.sel(row=selected, col=selected).values)
            if np.any(diagonal <= 0):
                raise np.linalg.LinAlgError(
                    "Conditional errors require positive Fisher diagonal entries."
                )
            data[column] = 1.0 / np.sqrt(diagonal)
    return names, selected, data


_LATEX_HEADERS = {
    _TableColumn.FIDUCIALS: "Fiducial",
    _TableColumn.MARGINALIZED: "Marginalized error",
    _TableColumn.FRACTIONAL: r"Fractional error (\%)",
    _TableColumn.CONDITIONAL: "Conditional error",
}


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
    r"""Build a LaTeX table of forecast constraints.

    Parameters
    ----------
    forecast : xarray.Dataset
        Forecast Dataset with matrices on ``('row', 'col')`` and optional
        ``fiducials`` and ``labels`` on ``row``. Marginalized and fractional
        errors require a stored covariance with positive variances.
        Conditional errors require a stored Fisher matrix with a positive
        diagonal, but not a covariance.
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
        Numeric columns to include in order, selected from ``"fiducials"``,
        ``"marginalized_errors"``, ``"fractional_errors"``, and
        ``"conditional_errors"``. Overrides ``fiducials`` when supplied.
        The parameter column is always first.

    Returns
    -------
    str
        LaTeX ``tabular`` with one row per parameter.

    Raises
    ------
    TypeError
        If forecast or parameter_labels has an incorrect type.
    ValueError
        If the inputs required by the chosen columns, display labels,
        parameter selection, or ``significant_digits`` are invalid or missing.
    KeyError
        If a selected parameter is absent.
    numpy.linalg.LinAlgError
        If covariance is not positive semidefinite or has nonpositive variances,
        or a selected Fisher diagonal entry is not positive.
    ImportError
        If Jinja2 is unavailable; install ``fimx[tables]``.

    Notes
    -----
    Marginalized errors are :math:`\sqrt{C_{ii}}`. Fractional errors are
    the marginalized errors divided by the absolute fiducial values and
    expressed as percentages; entries with zero fiducials are blank.
    Conditional errors are :math:`1/\sqrt{F_{ii}}`, with every other
    parameter held fixed.
    """
    if (
        isinstance(significant_digits, bool)
        or not isinstance(significant_digits, int)
        or significant_digits < 1
    ):
        raise ValueError("significant_digits must be a positive integer.")
    selected_columns = _table_columns(columns, fiducials)
    names, selected, values = _table_data(forecast, parameters, selected_columns)
    display = _display_labels(forecast, names, selected, parameter_labels)
    data: dict[str, list[str]] = {
        "Parameter": [
            f"${display[n]}$" if n in display else _escape(n) for n in selected
        ]
    }
    for column, numbers in values.items():
        data[_LATEX_HEADERS[column]] = [
            "" if np.isnan(value) else _significant(value, significant_digits)
            for value in numbers
        ]
    frame = pd.DataFrame(data)
    try:
        return frame.to_latex(index=False, escape=False)
    except ImportError as exc:
        raise ImportError(
            "LaTeX tables require Jinja2. Install it with uv add 'fimx[tables]'."
        ) from exc
