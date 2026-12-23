import io
import logging
from itertools import batched
from pathlib import Path

import pytest

from expense_agent.csv_reader import CsvFormatError, open_expense_file, read_rows
from expense_agent.models import RawExpense

HEADER = "date,description,amount,category,invoice_reference\n"


def rows_from(text: str) -> list[tuple[int, RawExpense]]:
    return list(read_rows(io.StringIO(text, newline="")))


def test_rows_are_numbered_from_one():
    rows = rows_from(HEADER + "2025-03-01,Chair,249.99,equipment,INV-1\n2025-03-02,Tea,3,meals,\n")

    assert rows == [
        (
            1,
            RawExpense(
                date="2025-03-01",
                description="Chair",
                amount="249.99",
                category="equipment",
                invoice_reference="INV-1",
            ),
        ),
        (2, RawExpense(date="2025-03-02", description="Tea", amount="3", category="meals")),
    ]


def test_headers_and_values_are_stripped():
    rows = rows_from(
        "  date,  description,amount,category,invoice_reference\n"
        " 03/15/2025,  Lunch  , 5, Meals ,\n"
    )

    assert rows == [
        (1, RawExpense(date="03/15/2025", description="Lunch", amount="5", category="Meals"))
    ]


def test_columns_are_matched_by_name_and_unknown_ones_ignored():
    rows = rows_from("note,amount,date,category,description,invoice_reference\nx,5,d,c,t,i\n")

    assert rows == [
        (
            1,
            RawExpense(amount="5", date="d", category="c", description="t", invoice_reference="i"),
        )
    ]


def test_blank_rows_are_skipped_and_not_numbered():
    rows = rows_from(HEADER + "\n ,, , ,\nd1,a,1,c,\n\nd2,b,2,c,\n\n")

    assert [(number, raw.date) for number, raw in rows] == [(1, "d1"), (2, "d2")]


def test_short_row_gets_blank_fields():
    assert rows_from(HEADER + "2025-03-01,Chair\n") == [
        (1, RawExpense(date="2025-03-01", description="Chair"))
    ]


def test_extra_cells_are_ignored_with_a_warning_naming_only_the_row(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING):
        rows = rows_from(HEADER + "d,secret lunch,1,meals,INV,surplus\n")

    assert rows[0][1].invoice_reference == "INV"
    assert "Row 1" in caplog.text
    assert "secret lunch" not in caplog.text
    assert "surplus" not in caplog.text


def test_header_only_file_has_no_rows():
    assert rows_from(HEADER) == []


@pytest.mark.parametrize("text", ["", "date,description,amount\n1,2,3\n"])
def test_missing_columns_raise(text: str):
    with pytest.raises(CsvFormatError, match="invoice_reference"):
        rows_from(text)


def test_malformed_csv_raises():
    with pytest.raises(CsvFormatError):
        rows_from(HEADER + 'd,"unterminated,1,meals,\n')


def test_bad_encoding_raises(tmp_path: Path):
    path = tmp_path / "latin.csv"
    path.write_bytes(HEADER.encode() + b"d,caf\xe9,1,meals,\n")

    with pytest.raises(CsvFormatError), open_expense_file(path) as file:
        list(read_rows(file))


def test_byte_order_mark_and_crlf_are_handled(tmp_path: Path):
    path = tmp_path / "excel.csv"
    path.write_bytes(b"\xef\xbb\xbf" + HEADER.encode().strip() + b"\r\nd,a,1,c,i\r\n")

    with open_expense_file(path) as file:
        rows = list(read_rows(file))

    assert rows == [
        (1, RawExpense(date="d", description="a", amount="1", category="c", invoice_reference="i"))
    ]


def test_quoted_field_keeps_commas_and_newlines():
    rows = rows_from(HEADER + 'd,"Chair, black\nwith arms",1,c,\n')

    assert rows[0][1].description == "Chair, black\nwith arms"


def test_rows_are_streamed_so_batches_arrive_before_a_later_error():
    text = HEADER + "d1,a,1,c,\nd2,b,2,c,\n" + 'd3,"broken,3,c,\n'
    batches = batched(read_rows(io.StringIO(text, newline="")), 2, strict=False)

    assert [number for number, _ in next(batches)] == [1, 2]
    with pytest.raises(CsvFormatError):
        next(batches)
