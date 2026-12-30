"""Input/output guards for Pulse AI v2.

Threat model, in one paragraph: the app accepts text and CSV files from
whoever is looking at it, and hands a CSV back.  The guards here bound
the size of everything that enters (file bytes, rows, columns, cell
length), parse CSV defensively (encoding fallback, no formula
evaluation, no unsafe deserialization anywhere in the project), and
neutralise spreadsheet formula injection in everything that leaves.
Nothing in this project reads secrets, environment credentials, or the
network.
"""

from __future__ import annotations

import csv
import io

MAX_FILE_BYTES = 5 * 1024 * 1024      # 5 MB upload ceiling
MAX_ROWS = 5_000                      # rows analysed per batch
MAX_COLUMNS = 50                      # columns accepted in an upload
MAX_CELL_CHARS = 5_000                # characters kept per cell
MAX_TEXT_CHARS = 10_000               # single-analysis ceiling (engine)

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "|", "%")


class InputRejected(ValueError):
    """Raised with a user-safe message when an upload breaks a limit."""


def check_file_size(size_bytes: int) -> None:
    if size_bytes > MAX_FILE_BYTES:
        raise InputRejected(
            f"File is {size_bytes / 1_048_576:.1f} MB; the limit is "
            f"{MAX_FILE_BYTES // 1_048_576} MB. Split the file and retry.")


def decode_csv_bytes(data: bytes) -> str:
    """Decode upload bytes: UTF-8 (with/without BOM) first, then a
    Latin-1 fallback so legacy Excel exports still open.  Never raises
    on encoding."""
    check_file_size(len(data))
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def parse_csv(data: bytes) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """Parse CSV bytes into (columns, rows, notices).

    Rows and columns are capped; over-long cells are truncated and the
    truncation is reported in ``notices`` rather than hidden.  Duplicate
    or empty headers are made unique so no column silently overwrites
    another.
    """
    text = decode_csv_bytes(data)
    notices: list[str] = []
    reader = csv.reader(io.StringIO(text))
    try:
        raw_rows = list(reader)
    except csv.Error as exc:                       # malformed quoting etc.
        raise InputRejected(f"Could not parse this CSV: {exc}") from exc
    raw_rows = [r for r in raw_rows if any(cell.strip() for cell in r)]
    if not raw_rows:
        raise InputRejected("The file contains no rows.")

    header = [h.strip() or f"column_{i + 1}" for i, h in enumerate(raw_rows[0])]
    if len(header) > MAX_COLUMNS:
        notices.append(f"Kept the first {MAX_COLUMNS} of {len(header)} columns.")
        header = header[:MAX_COLUMNS]
    seen: dict[str, int] = {}
    unique_header: list[str] = []
    for name in header:
        seen[name] = seen.get(name, 0) + 1
        unique_header.append(name if seen[name] == 1 else f"{name}_{seen[name]}")

    body = raw_rows[1:]
    if len(body) > MAX_ROWS:
        notices.append(f"Analysed the first {MAX_ROWS:,} of {len(body):,} rows.")
        body = body[:MAX_ROWS]

    truncated_cells = 0
    rows: list[dict[str, str]] = []
    for raw in body:
        row: dict[str, str] = {}
        for i, name in enumerate(unique_header):
            cell = raw[i] if i < len(raw) else ""
            if len(cell) > MAX_CELL_CHARS:
                cell = cell[:MAX_CELL_CHARS]
                truncated_cells += 1
            row[name] = cell
        rows.append(row)
    if truncated_cells:
        notices.append(
            f"{truncated_cells} cell(s) exceeded {MAX_CELL_CHARS:,} "
            "characters and were truncated.")
    if not rows:
        raise InputRejected("The file has a header but no data rows.")
    return unique_header, rows, notices


def neutralise_cell(value: object) -> str:
    """Make a cell safe to open in a spreadsheet.

    A cell whose first non-space character could start a formula
    (``=``, ``+``, ``-``, ``@``, tab, carriage return, ``|``, ``%``)
    is prefixed with an apostrophe, which spreadsheet applications
    display as plain text.  This is the standard CSV-injection defence
    and it is applied to every exported cell, including user text.
    """
    text = "" if value is None else str(value)
    stripped = text.lstrip(" \t")
    if stripped[:1] in _FORMULA_PREFIXES:
        return "'" + text
    return text


def rows_to_csv_bytes(columns: list[str], rows: list[dict]) -> bytes:
    """Serialise rows to CSV bytes with formula-injection neutralisation
    on every cell and header."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([neutralise_cell(c) for c in columns])
    for row in rows:
        writer.writerow([neutralise_cell(row.get(c, "")) for c in columns])
    return buffer.getvalue().encode("utf-8")
