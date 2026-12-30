"""Batch aggregation and the security guards around uploads/exports."""

import pytest

from pulse.batch import analyse_batch, summarise
from pulse.engine import SentimentEngine
from pulse.sample_data import SAMPLE_TEXTS
from pulse.security import (
    MAX_CELL_CHARS,
    MAX_COLUMNS,
    MAX_FILE_BYTES,
    MAX_ROWS,
    InputRejected,
    check_file_size,
    neutralise_cell,
    parse_csv,
    rows_to_csv_bytes,
)

engine = SentimentEngine()


# -- batch -------------------------------------------------------------------
def test_batch_summary_shape():
    results, summary = analyse_batch(engine, SAMPLE_TEXTS)
    assert summary["count"] == len(SAMPLE_TEXTS) == len(results)
    assert sum(summary["label_counts"].values()) == len(SAMPLE_TEXTS)
    assert sum(h["count"] for h in summary["histogram"]) == len(SAMPLE_TEXTS)
    assert summary["aspects"]
    assert summary["top_drivers"]
    assert summary["drift"] is not None


def test_batch_empty_is_safe():
    assert summarise([]) == {"count": 0}


def test_batch_caps_rows():
    _, summary = analyse_batch(engine, ["good"] * (MAX_ROWS + 50))
    assert summary["count"] == MAX_ROWS


def test_drift_detects_improvement():
    texts = ["Terrible service."] * 5 + ["Excellent service."] * 5
    _, summary = analyse_batch(engine, texts)
    assert summary["drift"]["mean_delta"] > 0
    assert summary["drift"]["positive_share_delta"] == 1.0


def test_batch_handles_non_strings():
    results, summary = analyse_batch(engine, [None, 42, "Excellent."])  # type: ignore[list-item]
    assert summary["count"] == 3
    assert results[2].label == "POSITIVE"


# -- CSV parsing guards ---------------------------------------------------------
def test_parse_basic_csv():
    columns, rows, notices = parse_csv(b"text,score\nhello,1\nworld,2\n")
    assert columns == ["text", "score"]
    assert rows[0]["text"] == "hello"
    assert notices == []


def test_parse_utf8_bom_and_latin1():
    _, rows, _ = parse_csv("text\ncafé\n".encode("utf-8-sig"))
    assert rows[0]["text"] == "café"
    _, rows, _ = parse_csv("text\ncafé\n".encode("latin-1"))
    assert rows[0]["text"] == "café"


def test_parse_duplicate_and_empty_headers_made_unique():
    columns, rows, _ = parse_csv(b"text,text,\na,b,c\n")
    assert len(set(columns)) == 3
    assert rows[0][columns[1]] == "b"


def test_parse_row_and_column_caps_reported():
    header = ",".join(f"c{i}" for i in range(MAX_COLUMNS + 5))
    body = "\n".join(",".join("x" for _ in range(MAX_COLUMNS + 5))
                     for _ in range(3))
    columns, _, notices = parse_csv(f"{header}\n{body}\n".encode())
    assert len(columns) == MAX_COLUMNS
    assert notices


def test_parse_long_cell_truncated_and_reported():
    data = ("text\n" + "a" * (MAX_CELL_CHARS + 100) + "\n").encode()
    _, rows, notices = parse_csv(data)
    assert len(rows[0]["text"]) == MAX_CELL_CHARS
    assert notices


def test_parse_empty_and_header_only_rejected():
    with pytest.raises(InputRejected):
        parse_csv(b"")
    with pytest.raises(InputRejected):
        parse_csv(b"text\n")


def test_file_size_limit():
    check_file_size(MAX_FILE_BYTES)               # at the limit: fine
    with pytest.raises(InputRejected):
        check_file_size(MAX_FILE_BYTES + 1)
    with pytest.raises(InputRejected):
        parse_csv(b"x" * (MAX_FILE_BYTES + 1))


def test_quoted_commas_and_newlines_survive():
    columns, rows, _ = parse_csv(b'text\n"hello, world"\n"line one\nline two"\n')
    assert rows[0]["text"] == "hello, world"
    assert "line two" in rows[1]["text"]


# -- formula injection ------------------------------------------------------------
@pytest.mark.parametrize("payload", [
    "=2+2", "+2+2", "-2+2", "@SUM(A1:A9)", "\t=cmd", "  =HYPERLINK(x)",
    "|calc", "%0A=cmd", "=cmd|' /C calc'!A0",
])
def test_formula_cells_neutralised(payload):
    safe = neutralise_cell(payload)
    assert safe.startswith("'")
    assert safe[1:] == payload


@pytest.mark.parametrize("value", ["hello", "3.14", "", "good service", None])
def test_ordinary_cells_untouched(value):
    expected = "" if value is None else value
    assert neutralise_cell(value) == expected


def test_export_neutralises_every_cell_and_header():
    data = rows_to_csv_bytes(
        ["text", "=evil_header"],
        [{"text": "=2+2", "=evil_header": "@SUM(A1)"},
         {"text": "lovely service", "=evil_header": "fine"}])
    text = data.decode("utf-8")
    assert "'=2+2" in text
    assert "'@SUM(A1)" in text
    assert "'=evil_header" in text
    assert "lovely service" in text


def test_no_dangerous_primitives_in_source():
    """The project must never grow eval/exec/pickle/network calls."""
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    banned = ("eval(", "exec(", "pickle", "marshal", "os.system",
              "subprocess", "requests.", "urllib.request", "socket.")
    offenders = []
    for path in list(root.glob("*.py")) + list((root / "pulse").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        for token in banned:
            if token in source:
                offenders.append(f"{path.name}: {token}")
    assert offenders == []
