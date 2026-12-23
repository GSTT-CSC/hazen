"""Writers for protocol results (xlsx workbook, CSV/TSV and JSON)."""

from __future__ import annotations

# Type Checking
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from hazenlib.protocols.engine import Table

# Python imports
import csv
import io
import json
import math
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Module imports
from matplotlib.figure import Figure
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image as PILImage

Record = dict[str, Any]

# Excel's "light red fill", for skipped, failed or rejected cells
MISSING_FILL = PatternFill("solid", fgColor="FFC7CE")

# Report images are scaled to this width (px) and laid out side by side
_IMAGE_WIDTH = 360
_IMAGE_GAP = 20
_ROW_HEIGHT = 20  # px, Excel's default row height
# Images are stored at twice their displayed width to stay sharp on zoom
_IMAGE_STORED_WIDTH = 2 * _IMAGE_WIDTH

# Montage cells: a caption strip above a square tile (px)
_TILE_SIZE = 400
_CAPTION_HEIGHT = 50
_CAPTION_CHARS = 54  # that fit across a tile
_MONTAGE_DPI = 100


@dataclass(frozen=True)
class ImageGroup:
    """Images shown together under one heading on an image sheet.

    Attributes:
        title: Heading written above the images, e.g. ``COR_SlicePosition``.
        paths: Image files, laid out left to right and stored as JPEG.

    """

    title: str
    paths: tuple[str, ...]


def write_workbook(
    table: Table,
    images: Mapping[str, Sequence[ImageGroup]],
    path: str | Path,
    confirmation: Sequence[Record] = (),
) -> None:
    """Write the results table and one image sheet per test to *path*.

    Units are kept in each cell's number format so values stay numeric,
    skipped and failed cells are filled red, and each test's name is
    merged down its rows. *confirmation*, one record per image, goes on
    a sheet of its own after the results.
    """
    wb = Workbook()
    ws = wb.worksheets[0]
    ws.title = "Results"
    _write_results(ws, table)
    if confirmation:
        _write_confirmation(wb.create_sheet("Confirmation"), confirmation)
    tests = dict.fromkeys(row.test for row in table.rows)
    for test in [*tests, *(t for t in images if t not in tests)]:
        if images.get(test):
            _add_image_sheet(wb.create_sheet(test[:31]), images[test])
    wb.save(path)


def _write_results(ws: Any, table: Table) -> None:
    ws.append(["test", "measurement", *table.columns])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "C2"

    # First and last row of each test, to merge its name down them
    spans: dict[str, list[int]] = {}
    for row_number, row in enumerate(table.rows, start=2):
        if row.test not in spans:
            ws.cell(row_number, 1, row.test)
        spans.setdefault(row.test, [row_number, row_number])[1] = row_number
        ws.cell(row_number, 2, row.measurement)
        for col, column in enumerate(table.columns, start=3):
            value = row.cells.get(column)
            if value is None:
                continue
            cell = ws.cell(row_number, col)
            if value.missing or value.failed:
                cell.fill = MISSING_FILL
            if value.missing:
                continue
            cell.value = value.value
            if value.unit:
                cell.number_format = f'General" {value.unit}"'

    for first, last in spans.values():
        if last > first:
            ws.merge_cells(
                start_row=first,
                end_row=last,
                start_column=1,
                end_column=1,
            )
        ws.cell(first, 1).alignment = Alignment(vertical="top")
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 32
    for col in range(3, len(table.columns) + 3):
        ws.column_dimensions[get_column_letter(col)].width = 14


def _write_confirmation(ws: Any, records: Sequence[Record]) -> None:
    """Write one row per image, with the user's answer."""
    ws.append(list(records[0]))
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"
    for record in records:
        # An empty string would make a cell that is not blank
        ws.append([None if v == "" else v for v in record.values()])
    for col, width in enumerate((16, 20, 8, 16, 26, 20), start=1):
        ws.column_dimensions[get_column_letter(col)].width = width


def _add_image_sheet(ws: Any, groups: Sequence[ImageGroup]) -> None:
    """Write each group as a heading row followed by its images."""
    columns = max(len(g.paths) for g in groups)
    for col in range(1, columns + 1):
        # Excel column width in characters is roughly (px - 5) / 7
        ws.column_dimensions[get_column_letter(col)].width = (
            _IMAGE_WIDTH + _IMAGE_GAP - 5
        ) / 7

    row = 1
    for group in groups:
        ws.cell(row, 1, group.title).font = Font(bold=True)
        row += 1
        tallest = 0
        for col, image_path in enumerate(group.paths, start=1):
            image = _downscaled(image_path)
            image.height = round(image.height * _IMAGE_WIDTH / image.width)
            image.width = _IMAGE_WIDTH
            tallest = max(tallest, image.height)
            ws.add_image(image, f"{get_column_letter(col)}{row}")
        row += math.ceil(tallest / _ROW_HEIGHT) + 1


def _downscaled(path: str) -> Image:
    """Load an image as a reduced JPEG so the workbook stays small."""
    with PILImage.open(path) as src:
        src.thumbnail((_IMAGE_STORED_WIDTH, src.height))
        flat = PILImage.new("RGB", src.size, "white")
        flat.paste(src, mask=src.getchannel("A") if "A" in src.mode else None)
    buffer = io.BytesIO()
    flat.save(buffer, format="jpeg", quality=85)
    # openpyxl reads the bytes back from the image's file at save time
    return Image(PILImage.open(buffer))


@dataclass(frozen=True)
class Tile:
    """One cell of a montage.

    Attributes:
        row: Montage row, e.g. ``HEAD_TRA``.
        column: Montage column, shared by the same figure on every row.
        caption: Text written above the tile.
        path: Image file, or None for a failed or skipped step.

    """

    row: str
    column: str
    caption: str
    path: str | None


def make_montage(tiles: Sequence[Tile], path: str | Path) -> None:
    """Save *tiles* as one image for a visual check of a whole session.

    Rows and columns are in order of first appearance. A tile with no
    image is drawn grey, and a cell with no tile is left empty.
    """
    rows = list(dict.fromkeys(t.row for t in tiles))
    columns = list(dict.fromkeys(t.column for t in tiles))
    cell_height = _TILE_SIZE + _CAPTION_HEIGHT
    width, height = len(columns) * _TILE_SIZE, len(rows) * cell_height
    fig = Figure(
        figsize=(width / _MONTAGE_DPI, height / _MONTAGE_DPI),
        dpi=_MONTAGE_DPI,
    )
    for tile in tiles:
        left = columns.index(tile.column) * _TILE_SIZE / width
        bottom = 1 - (rows.index(tile.row) + 1) * cell_height / height
        ax = fig.add_axes(
            (left, bottom, _TILE_SIZE / width, _TILE_SIZE / height),
        )
        ax.set(xticks=[], yticks=[], frame_on=False)
        if tile.path is None:
            ax.set(facecolor="lightgrey", frame_on=True)
            ax.spines[:].set_visible(False)
        else:
            with PILImage.open(tile.path) as image:
                ax.imshow(image.convert("RGB"), interpolation="lanczos")
        fig.text(
            left + _TILE_SIZE / width / 2,
            bottom + (_TILE_SIZE + _CAPTION_HEIGHT / 2) / height,
            textwrap.fill(tile.caption, _CAPTION_CHARS),
            ha="center",
            va="center",
            fontsize=9,
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def table_records(table: Table) -> list[Record]:
    """The results table as records for CSV/TSV/JSON.

    Units are written after each value, e.g. ``97.0 %``. A value that
    failed as its image was rejected is ``97.0 % (failed)`` and one
    hazen could not measure is ``failed``. Skipped cells are left empty
    like blank ones.
    """
    records = []
    for row in table.rows:
        record: Record = {"test": row.test, "measurement": row.measurement}
        for column in table.columns:
            cell = row.cells.get(column)
            if cell is None or cell.missing:
                failed = cell is not None and cell.failed
                record[column] = "failed" if failed else ""
                continue
            value = _cell_value(cell.value)
            if cell.unit:
                value = f"{value} {cell.unit}"
            record[column] = f"{value} (failed)" if cell.failed else value
        records.append(record)
    return records


def write_records(
    records: Sequence[Record],
    fmt: str,
    path: str | Path = "-",
) -> None:
    """Write records as json, csv or tsv to *path* (``"-"`` for stdout)."""
    if fmt not in {"json", "csv", "tsv"}:
        msg = f"Unrecognised format {fmt!r}"
        raise ValueError(msg)

    if path == "-":
        _write_records(records, fmt, sys.stdout)
        return
    with Path(path).open("w", newline="") as fh:
        _write_records(records, fmt, fh)


def _write_records(records: Sequence[Record], fmt: str, fh: Any) -> None:
    if fmt == "json":
        json.dump(
            [{k: _cell_value(v) for k, v in r.items()} for r in records],
            fh,
            indent=2,
        )
        fh.write("\n")
        return
    if not records:
        return
    writer = csv.DictWriter(
        fh,
        fieldnames=list(records[0].keys()),
        delimiter="," if fmt == "csv" else "\t",
    )
    writer.writeheader()
    for record in records:
        writer.writerow({k: _cell_value(v) for k, v in record.items()})


def _cell_value(value: Any) -> Any:
    """Convert a value to something Excel/CSV/JSON can store."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        return value.item()  # numpy scalar
    except (AttributeError, ValueError):
        return str(value)
