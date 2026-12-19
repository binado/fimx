"""Command-line tables of forecast constraints."""

import json
from enum import Enum
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from ..io import load_dataset
from ..tables import _table_columns, _table_data, _TableColumn, latex_table


class TableFormat(str, Enum):
    """Output formats for the table command."""

    TEX = "tex"
    CSV = "csv"
    JSON = "json"


def _format_records(
    frame: pd.DataFrame, output_format: TableFormat, significant_digits: int | None
) -> str:
    """Render error rows, optionally rounding to the requested significant digits."""
    spec = f".{significant_digits}g" if significant_digits is not None else None
    if output_format is TableFormat.JSON:
        if spec is not None:
            frame = frame.assign(
                **{
                    column: frame[column].map(
                        lambda value: float(format(value, spec)), na_action="ignore"
                    )
                    for column in frame.columns
                    if column != "parameter"
                }
            )
        nullable = frame.astype(object).where(frame.notna(), None)
        return json.dumps(nullable.to_dict(orient="records"), indent=2, allow_nan=False)
    return frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format=f"%{spec}" if spec is not None else None,
    ).removesuffix("\n")


def table(
    file: Annotated[Path, typer.Argument(help="HDF5/NetCDF4 forecast Dataset.")],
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
        list[_TableColumn] | None,
        typer.Option(
            "--cols",
            help="Numeric columns in order; repeat. Overrides --fiducials.",
        ),
    ] = None,
) -> None:
    """Print forecast constraints as tex, csv, or json."""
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
            _, selected, values = _table_data(
                forecast, parameters, _table_columns(columns, fiducials)
            )
            frame = pd.DataFrame(
                {
                    "parameter": selected,
                    **{
                        "fiducial"
                        if column is _TableColumn.FIDUCIALS
                        else column.value: data
                        for column, data in values.items()
                    },
                }
            )
            text = _format_records(frame, output_format, significant_digits)
        if output_file is not None:
            output_file.write_text(text)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError, ImportError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    if output_file is None:
        typer.echo(text)
    else:
        typer.echo(f"Saved table to {output_file}", err=True)
