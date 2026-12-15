"""Run the analysis on a CSV from data_generation.py and refresh all outputs."""

import argparse
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from openpyxl import load_workbook
from openpyxl.workbook.properties import CalcProperties

from analysis import prepare
from build_dashboard import build
from data_generation import RAW_FILE, ROOT
from figures import save_charts
from report import write_report


def export_excel(df: pd.DataFrame, path: Path) -> None:
    """Populate the formatted template. Summary formulas refer to its resizable table."""
    book = load_workbook(ROOT / "templates" / "results.xlsx")
    sheet = book["Cleaned Data"]
    columns = [cell.value for cell in sheet[1]]
    table = sheet.tables["Comments"]
    # Reuse the template's data row, including its date, currency and text formats.
    styles = [(copy(c.alignment), c.number_format, copy(c.font)) for c in sheet[2]]
    for index, record in enumerate(df[columns].itertuples(index=False, name=None), 2):
        sheet.row_dimensions[index].height = sheet.row_dimensions[2].height
        for col, (value, style) in enumerate(zip(record, styles, strict=True), 1):
            cell = sheet.cell(index, col, value)
            if isinstance(value, str):
                cell.data_type = "s"
            if index > 2:
                cell.alignment, cell.number_format, cell.font = style
    table.ref = sheet.dimensions
    if table.autoFilter is not None:
        table.autoFilter.ref = table.ref
    book.calculation = CalcProperties(calcMode="auto", fullCalcOnLoad=True)
    book.save(path)
    book.close()


def run(source: Path = RAW_FILE, output: Path = ROOT) -> pd.DataFrame:
    """Validate first. Generate in a staging directory before replacing previous results."""
    if source.suffix.lower() != ".csv":
        raise ValueError("Expected a CSV input.")
    if source.resolve() in {
        (output / f).resolve()
        for f in ("jordan_ss_cleaned.csv", "predictions.csv", "correlations.csv")
    }:
        raise ValueError("Use a separate output directory to avoid replacing the input CSV.")
    raw = pd.read_csv(source, encoding="utf-8-sig", keep_default_na=False)
    df = prepare(raw)
    removed = len(raw) - len(df)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        df.to_csv(
            stage / "jordan_ss_cleaned.csv",
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d %H:%M:%S",
        )
        export_excel(df, stage / "jordan_ss_cleaned.xlsx")
        charts = save_charts(df, stage / "charts")
        evaluation, correlations = build(df, stage)
        write_report(df, removed, charts, stage / "project_report.docx", evaluation, correlations)
        (output / "charts").mkdir(exist_ok=True)
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                path.replace(output / path.relative_to(stage))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_FILE)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        df = run(args.input, args.output_dir)
    except PermissionError as exc:
        parser.error(f"Close open output files and check write permissions: {exc}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Retained {len(df):,} records and {df.comment_text.nunique():,} distinct comments.")
    print(f"Generated labels matching TextBlob: {df.label_match.mean():.1%}")
    print(f"Mean engagement: {df.engagement_score.mean():.1f}")
    print(
        "Saved START.html, model results, correlations, cleaned data, six charts and Word report."
    )


if __name__ == "__main__":
    main()
