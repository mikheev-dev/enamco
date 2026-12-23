"""Streams expense rows from a CSV file, so large files never have to fit in memory."""

import csv
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from expense_agent.models import RawExpense

COLUMNS = tuple(RawExpense.model_fields)

logger = logging.getLogger(__name__)


class CsvFormatError(Exception):
    """The file cannot be read as an expense CSV."""


def open_expense_file(path: Path) -> TextIO:
    """Open a file for `read_rows`; a byte order mark, as written by Excel, is dropped."""
    return path.open(encoding="utf-8-sig", newline="")


def read_rows(file: TextIO) -> Iterator[tuple[int, RawExpense]]:
    """Yield `(number, expense)` for each non-blank data row, numbered from 1.

    Raises `CsvFormatError` as soon as the bad part of the file is reached.
    """
    reader = csv.reader(file, strict=True)
    try:
        header = [name.strip() for name in next(reader, [])]
        if missing := [name for name in COLUMNS if name not in header]:
            raise CsvFormatError(f"missing required columns: {', '.join(missing)}")

        number = 0
        for cells in reader:
            values = [cell.strip() for cell in cells]
            if not any(values):
                continue
            number += 1
            if len(values) > len(header):
                logger.warning("Row %d has more cells than the header; extras ignored", number)
            by_column = dict(zip(header, values, strict=False))
            yield number, RawExpense(**{name: by_column.get(name, "") for name in COLUMNS})
    except UnicodeDecodeError as error:
        raise CsvFormatError("the file is not valid UTF-8") from error
    except csv.Error as error:
        raise CsvFormatError(f"malformed CSV near line {reader.line_num}: {error}") from error
