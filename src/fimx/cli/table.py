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
from ..tables import _marginalized_errors, _table_columns, latex_table


class TableFormat(str, Enum):
    """Output formats for the table command."""

    TEX = "tex"
    CSV = "csv"
    JSON = "json"


class TableColumn(str, Enum):
    """Selectable numeric columns for the table command."""

    FIDUCIALS = "fiducials"
    SIGMA = "sigma"


def _error_frame(
    forecast: xr.Dataset,
    parameters: Sequence[str] | None,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Build one row per parameter and put numeric columns in selection order."""
    _, selected, sigma, fiducials = _marginalized_errors(
        forecast, parameters, "fiducials" in columns
    )
    data: dict[str, list[str] | NDArray[np.float64]] = {"parameter": selected}
    for column in columns:
        if column == "sigma":
            data["sigma"] = sigma
        elif fiducials is not None:
            data["fiducial"] = fiducials
    return pd.DataFrame(data)


def _format_records(
    frame: pd.DataFrame, output_format: TableFormat, significant_digits: int | None
) -> str:
    """Render error rows, optionally rounding to the requested significant digits."""
    spec = f".{significant_digits}g" if significant_digits is not None else None
    if output_format is TableFormat.JSON:
        if spec is not None:
            frame = frame.assign(
                **{
                    column: frame[column].map(lambda value: float(format(value, spec)))
                    for column in frame.columns
                    if column != "parameter"
                }
            )
        return json.dumps(frame.to_dict(orient="records"), indent=2, allow_nan=False)
    return frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format=f"%{spec}" if spec is not None else None,
    ).removesuffix("\n")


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
            help="Output format; csv/json use plain parameter names.",
        ),
    ] = TableFormat.TEX,
    significant_digits: Annotated[
        int | None,
        typer.Option(
            "--significant-digits",
            min=1,
            help="Significant digits (default: 2 for tex; full precision for csv/json).",
        ),
    ] = None,
    parameters: Annotated[
        list[str] | None,
        typer.Option("--parameters", help="Parameters to tabulate, in order; repeat."),
    ] = None,
    fiducials: Annotated[
        bool, typer.Option("--fiducials/--no-fiducials", help="Add a fiducial column.")
    ] = False,
    cols: Annotated[
        list[TableColumn] | None,
        typer.Option(
            "--cols",
            help="Numeric columns in order; repeat. Overrides --fiducials.",
        ),
    ] = None,
) -> None:
    """Print marginalized errors from a stored covariance as tex, csv, or json."""
    try:
        forecast = load_dataset(file)
        columns = [column.value for column in cols] if cols else None
        if output_format is TableFormat.TEX:
            text = latex_table(
                forecast,
                parameters=parameters,
                significant_digits=2
                if significant_digits is None
                else significant_digits,
                fiducials=fiducials,
                columns=columns,
            )
        else:
            text = _format_records(
                _error_frame(forecast, parameters, _table_columns(columns, fiducials)),
                output_format,
                significant_digits,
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
