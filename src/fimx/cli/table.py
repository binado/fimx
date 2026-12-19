"""Command-line tables of marginalized errors."""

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


def _error_frame(
    forecast: xr.Dataset,
    parameters: Sequence[str] | None,
    fiducials: bool,
) -> pd.DataFrame:
    """Return marginalized errors with one row per parameter.

    Columns are ``parameter``, optionally ``fiducial``, then ``sigma``.
    """
    _, selected, sigma, fiducial_values = _marginalized_errors(
        forecast, parameters, fiducials
    )
    data: dict[str, tuple[str, NDArray[np.float64]]] = {"sigma": ("row", sigma)}
    if fiducial_values is not None:
        data = {"fiducial": ("row", fiducial_values), **data}
    frame = xr.Dataset(data, coords={"row": selected}).to_dataframe()
    return frame.rename_axis("parameter").reset_index()


def _format_records(frame: pd.DataFrame, output_format: TableFormat) -> str:
    """Render error rows as CSV or pretty-printed JSON at full precision."""
    if output_format is TableFormat.JSON:
        return json.dumps(frame.to_dict(orient="records"), indent=2)
    return frame.to_csv(index=False, lineterminator="\n").removesuffix("\n")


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
                _error_frame(forecast, parameters, fiducials), output_format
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
