from types import SimpleNamespace

import pytest

from maintidoc.document_processing import _reconstruct_table_rows


class FakePage:
    def __init__(self, words):
        self.words = words

    def get_text(self, mode, sort=True):
        assert mode == "words"
        return self.words


class FakeTable:
    def __init__(self, cells, row_count=2, col_count=2):
        self.cells = cells
        self.row_count = row_count
        self.col_count = col_count


def make_words():
    return [
        (1, 2, 4, 5, "Alpha", 0, 0, 0),
        (11, 2, 14, 5, "Bravo", 0, 0, 1),
        (1, 12, 4, 15, "Charlie", 0, 1, 0),
        (11, 12, 14, 15, "Delta", 0, 1, 1),
    ]


def make_cells():
    return [
        (0, 0, 10, 10),
        (10, 0, 20, 10),
        (0, 10, 10, 20),
        (10, 10, 20, 20),
    ]


@pytest.mark.parametrize(
    "cell_order",
    [
        [0, 1, 2, 3],
        [0, 2, 1, 3],
        [3, 1, 2, 0],
    ],
)
def test_reconstruct_table_rows_independent_of_cell_order(cell_order):
    cells = make_cells()
    table = FakeTable([cells[index] for index in cell_order])
    page = FakePage(make_words())

    result = _reconstruct_table_rows(page, table)

    assert result == [
        ["Alpha", "Bravo"],
        ["Charlie", "Delta"],
    ]


def test_reconstruct_table_rows_preserves_empty_cells():
    cells = make_cells()
    words = make_words()[:3]

    result = _reconstruct_table_rows(
        FakePage(words),
        FakeTable(cells),
    )

    assert result == [
        ["Alpha", "Bravo"],
        ["Charlie", ""],
    ]


def test_reconstruct_table_rows_rejects_inconsistent_dimensions():
    table = FakeTable(
        make_cells(),
        row_count=3,
        col_count=2,
    )

    with pytest.raises(ValueError, match="geometry"):
        _reconstruct_table_rows(FakePage(make_words()), table)


def test_reconstruct_table_rows_returns_empty_for_no_cells():
    table = FakeTable([], row_count=2, col_count=2)

    result = _reconstruct_table_rows(FakePage([]), table)

    assert result == []
