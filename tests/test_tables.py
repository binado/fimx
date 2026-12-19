"""Tables of marginalized errors: LaTeX, CSV, and JSON output."""

import csv
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
from typer.testing import CliRunner

from fimx import latex_table, matrix
from fimx.cli import app
from fimx.io import save_dataset

runner = CliRunner()


@pytest.fixture
def forecast() -> xr.Dataset:
    """Provide a covariance with sigma equal to 2 and 3."""
    return xr.Dataset({"covariance": matrix([[4, -3], [-3, 9]], ["a", "b"])})


def test_values_order_and_input_unchanged(forecast: xr.Dataset) -> None:
    original = forecast.copy(deep=True)
    table = latex_table(forecast)
    assert r"\begin{tabular}" in table
    assert table.index("2.0") < table.index("3.0")
    xr.testing.assert_identical(forecast, original)


@pytest.mark.parametrize(
    ("variance", "digits", "expected"),
    [
        (0.012345**2, 1, "0.01"),
        (0.012345**2, 3, "0.0123"),
        (0.01, 2, "0.10"),
        (1.0, 1, "1"),
        (1e-10, 2, r"$1.0\times10^{-5}$"),
        (900.0, 1, r"$3\times10^{1}$"),
    ],
)
def test_significant_digits(variance: float, digits: int, expected: str) -> None:
    ds = xr.Dataset({"covariance": matrix([[variance, 0], [0, 1]], ["a", "b"])})
    assert expected in latex_table(ds, significant_digits=digits)


def test_labels_and_selection(forecast: xr.Dataset) -> None:
    forecast["labels"] = ("row", [r"\alpha", r"\beta"])
    table = latex_table(
        forecast, parameters=["b", "a"], parameter_labels={"a": r"\gamma"}
    )
    assert table.index(r"$\beta$") < table.index(r"$\gamma$")
    assert r"$\alpha$" not in table


def test_plain_names_are_escaped() -> None:
    ds = xr.Dataset({"covariance": matrix([[4, 0], [0, 9]], ["w_0", "w_a"])})
    assert r"w\_0" in latex_table(ds)


def test_fiducials(forecast: xr.Dataset) -> None:
    with pytest.raises(ValueError, match="fiducials"):
        latex_table(forecast, fiducials=True)
    forecast["fiducials"] = ("row", [0.5, 1.5])
    table = latex_table(forecast, fiducials=True)
    assert "Fiducial" in table
    assert "0.50" in table
    assert "Fiducial" not in latex_table(forecast)


@pytest.mark.parametrize("digits", [0, -1, 1.5, True])
def test_invalid_digits(forecast: xr.Dataset, digits: Any) -> None:
    with pytest.raises(ValueError, match="significant_digits"):
        latex_table(forecast, significant_digits=digits)


def test_invalid_inputs(forecast: xr.Dataset) -> None:
    with pytest.raises(KeyError):
        latex_table(forecast, parameters=["z"])
    with pytest.raises(ValueError, match="covariance"):
        latex_table(forecast.drop_vars("covariance"))
    bad = xr.Dataset({"covariance": matrix([[1, 2], [2, 1]], ["a", "b"])})
    with pytest.raises(np.linalg.LinAlgError):
        latex_table(bad)


@pytest.fixture
def forecast_file(tmp_path: Path) -> Path:
    path = tmp_path / "forecast.nc"
    fisher = matrix([[0.25, 0], [0, 1 / 9]], ["a", "b"])
    save_dataset(
        path,
        fisher,
        covariance=matrix([[4, 0], [0, 9]], ["a", "b"]),
        fiducials=xr.DataArray([0.5, 1.5], dims="row", coords={"row": ["a", "b"]}),
    )
    return path


def test_cli_stdout_and_options(forecast_file: Path) -> None:
    result = runner.invoke(
        app,
        ["table", str(forecast_file), "--significant-digits", "3", "--fiducials"],
    )
    assert result.exit_code == 0
    assert "2.00" in result.stdout
    assert "Fiducial" in result.stdout


def test_cli_output_file(forecast_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "table.tex"
    result = runner.invoke(
        app, ["table", str(forecast_file), "-o", str(out), "--parameters", "b"]
    )
    assert result.exit_code == 0
    assert r"\begin{tabular}" in out.read_text()
    assert "3.0" in out.read_text()


def test_cli_errors(forecast_file: Path) -> None:
    result = runner.invoke(app, ["table", str(forecast_file), "--parameters", "z"])
    assert result.exit_code == 2
    assert "Error" in result.output


def test_cli_format_tex(forecast_file: Path) -> None:
    result = runner.invoke(
        app, ["table", str(forecast_file), "--format", "tex", "--parameters", "b"]
    )
    assert result.exit_code == 0
    assert "b & 3.0 \\\\" in result.stdout.splitlines()


def test_cli_format_csv(forecast_file: Path) -> None:
    result = runner.invoke(
        app, ["table", str(forecast_file), "--format", "csv", "--fiducials"]
    )
    assert result.exit_code == 0
    assert result.stdout.splitlines() == [
        "parameter,fiducial,sigma",
        "a,0.5,2.0",
        "b,1.5,3.0",
    ]


def test_cli_format_json(forecast_file: Path) -> None:
    result = runner.invoke(
        app, ["table", str(forecast_file), "--format", "json", "--fiducials"]
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout) == [
        {"parameter": "a", "fiducial": 0.5, "sigma": 2.0},
        {"parameter": "b", "fiducial": 1.5, "sigma": 3.0},
    ]


def test_cli_csv_output_file(forecast_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "table.csv"
    result = runner.invoke(
        app,
        [
            "table",
            str(forecast_file),
            "-o",
            str(out),
            "--format",
            "csv",
            "--parameters",
            "b",
        ],
    )
    assert result.exit_code == 0
    assert out.read_text().splitlines() == ["parameter,sigma", "b,3.0"]


def test_cli_json_output_file(forecast_file: Path, tmp_path: Path) -> None:
    out = tmp_path / "table.json"
    result = runner.invoke(
        app,
        [
            "table",
            str(forecast_file),
            "-o",
            str(out),
            "--format",
            "json",
            "--parameters",
            "b",
        ],
    )
    assert result.exit_code == 0
    assert json.loads(out.read_text()) == [{"parameter": "b", "sigma": 3.0}]


def test_cli_csv_keeps_full_precision(tmp_path: Path) -> None:
    path = tmp_path / "forecast.nc"
    save_dataset(
        path,
        matrix([[0.5, 0], [0, 1 / 9]], ["a", "b"]),
        covariance=matrix([[2, 0], [0, 9]], ["a", "b"]),
    )
    result = runner.invoke(
        app,
        ["table", str(path), "--format", "csv", "--significant-digits", "1"],
    )
    assert result.exit_code == 0
    row = next(csv.DictReader(io.StringIO(result.stdout)))
    assert float(row["sigma"]) == float(np.sqrt(2.0))


def test_cli_json_keeps_full_precision(tmp_path: Path) -> None:
    path = tmp_path / "forecast.nc"
    save_dataset(
        path,
        matrix([[0.5, 0], [0, 1 / 9]], ["a", "b"]),
        covariance=matrix([[2, 0], [0, 9]], ["a", "b"]),
    )
    result = runner.invoke(
        app,
        ["table", str(path), "--format", "json", "--significant-digits", "1"],
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout)[0] == {
        "parameter": "a",
        "sigma": float(np.sqrt(2.0)),
    }


@pytest.mark.parametrize("output_format", ["csv", "json"])
def test_cli_machine_format_errors(forecast_file: Path, output_format: str) -> None:
    result = runner.invoke(
        app,
        ["table", str(forecast_file), "--format", output_format, "--parameters", "z"],
    )
    assert result.exit_code == 2
    assert "Error" in result.output


def test_cli_format_is_case_insensitive(forecast_file: Path) -> None:
    result = runner.invoke(
        app, ["table", str(forecast_file), "--format", "JSON", "--parameters", "b"]
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout) == [{"parameter": "b", "sigma": 3.0}]


def test_cli_invalid_format(forecast_file: Path) -> None:
    result = runner.invoke(app, ["table", str(forecast_file), "--format", "xml"])
    assert result.exit_code == 2
