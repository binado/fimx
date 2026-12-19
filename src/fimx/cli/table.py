"""Command-line tables of marginalized errors."""

import io
import json
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
import xarray as xr
from numpy.typing import NDArray

from ..io import load_dataset
from ..tables import _marginalized_errors, latex_table


class TableFormat(str, Enum):
    """Output formats for the table command."""

    TEX = "tex"
    CSV = "csv"
    JSON = "json"


def _error_records(
    forecast: xr.Dataset,
    parameters: Sequence[str] | None,
    fiducials: bool,
) -> list[dict[str, str | float]]:
    """Return marginalized errors as plain-name records with full precision.

    Values come from ``Dataset.to_dict(data="list")``, which converts them
    to native Python objects; the nested xarray schema is flattened into
    one record per parameter.
    """
    _, selected, sigma, fiducial_values = _marginalized_errors(
        forecast, parameters, fiducials
    )
    variables: dict[str, tuple[str, NDArray[np.float64]]] = {"sigma": ("row", sigma)}
    if fiducial_values is not None:
        variables = {"fiducial": ("row", fiducial_values), **variables}
    data = xr.Dataset(variables, coords={"row": selected}).to_dict(data="list")[
        "data_vars"
    ]
    records: list[dict[str, str | float]] = []
    for index, name in enumerate(selected):
        record: dict[str, str | float] = {"parameter": name}
        if fiducial_values is not None:
            record["fiducial"] = data["fiducial"]["data"][index]
        record["sigma"] = data["sigma"]["data"][index]
        records.append(record)
    return records


def _format_records(
    records: list[dict[str, str | float]], output_format: TableFormat
) -> str:
    """Render error records as CSV or pretty-printed JSON."""
    if output_format is TableFormat.JSON:
        return json.dumps(records, indent=2)
    buffer = io.StringIO()
    pd.DataFrame(records).to_csv(buffer, index=False)
    return buffer.getvalue().removesuffix("\n")


def table(
    file: Annotated[Path, typer.Argument(help="HDF5/NetCDF4 Dataset with covariance.")],
    output_file: Annotated[
        Path | None,
        typer.Option("--output-file", "-o", help="Write the table here, not stdout."),
    ] = None,
    output_format: Annotated[
        TableFormat,
        typer.Option(
            "--format",
            case_sensitive=False,
            help="Output format; csv/json use plain names and full precision.",
        ),
    ] = TableFormat.TEX,
    significant_digits: Annotated[
        int,
        typer.Option(
            "--significant-digits", min=1, help="Significant digits (tex only)."
        ),
    ] = 2,
    parameters: Annotated[
        list[str] | None,
        typer.Option("--parameters", help="Parameters to tabulate, in order; repeat."),
    ] = None,
    fiducials: Annotated[
        bool, typer.Option("--fiducials/--no-fiducials", help="Add a fiducial column.")
    ] = False,
) -> None:
    """Print marginalized errors from a stored covariance as tex, csv, or json."""
    try:
        forecast = load_dataset(file)
        if output_format is TableFormat.TEX:
            text = latex_table(
                forecast,
                parameters=parameters,
                significant_digits=significant_digits,
                fiducials=fiducials,
            )
        else:
            text = _format_records(
                _error_records(forecast, parameters, fiducials), output_format
            )
        if output_file is not None:
            output_file.write_text(text)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError, ImportError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    if output_file is None:
        typer.echo(text)
    else:
        typer.echo(f"Saved table to {output_file}", err=True)
