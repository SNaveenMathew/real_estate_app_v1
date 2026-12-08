"""The compact _GOLDEN_ROWS table must stay a faithful table of GoldenExample fields.

The rows are plain dicts, so a typo in a keyword would fail only when GoldenExample(**row) runs at
import time, and a duplicated id would silently shadow an example in get_example(). These checks make
both failures explicit and keep the row order and the loaded examples in step.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import fields

from eval.golden_set import GOLDEN_SET, GoldenExample, _GOLDEN_ROWS

FIELDS = {field.name for field in fields(GoldenExample)}
REQUIRED = {"id", "agent", "question"}


def test_every_row_has_the_required_fields():
    missing = [row.get("id", "<no id>") for row in _GOLDEN_ROWS if not REQUIRED <= set(row)]
    assert not missing, f"rows without id/agent/question: {missing}"


def test_every_row_key_is_a_golden_example_field():
    unknown = sorted({key for row in _GOLDEN_ROWS for key in row if key not in FIELDS})
    assert not unknown, f"unknown GoldenExample fields in _GOLDEN_ROWS: {unknown}"


def test_row_ids_are_unique_and_complete():
    ids = [row["id"] for row in _GOLDEN_ROWS]
    assert all(isinstance(example_id, str) and example_id for example_id in ids)
    duplicates = [example_id for example_id, count in Counter(ids).items() if count > 1]
    assert not duplicates, f"duplicate golden ids: {duplicates}"


def test_rows_and_loaded_examples_agree_in_order():
    assert len(_GOLDEN_ROWS) == len(GOLDEN_SET)
    assert [row["id"] for row in _GOLDEN_ROWS] == [example.id for example in GOLDEN_SET]
