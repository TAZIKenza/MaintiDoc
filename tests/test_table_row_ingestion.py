from maintidoc.ingestion import build_table_row_documents


def make_table():
    return {
        "document_id": "SAN-MAN-001",
        "revision": "1.1",
        "document_hash": "test-hash",
        "element_id": "page_0007_table_01",
        "modality": "table",
        "page": 7,
        "text": "Tableau historique",
        "rows": [
            ["Ticket", "Date", "Actif", "Observation / suite"],
            ["INC-117", "2026-10-02", "Disque B03", "Pre-alerte"],
            ["INC-125", "2026-10-04", "Disque B04", "Controle"],
        ],
    }


def test_creates_one_document_per_data_row():
    rows = build_table_row_documents([make_table()])

    assert len(rows) == 2
    assert all(row["modality"] == "table_row" for row in rows)


def test_skips_header_and_preserves_row_numbers():
    rows = build_table_row_documents([make_table()])

    assert rows[0]["row_index"] == 2
    assert rows[0]["element_id"] == "page_0007_table_01_row_002"
    assert rows[1]["row_index"] == 3
    assert rows[1]["element_id"] == "page_0007_table_01_row_003"


def test_includes_column_names_and_values():
    rows = build_table_row_documents([make_table()])

    text = rows[0]["text"]

    assert "Ticket: INC-117" in text
    assert "Date: 2026-10-02" in text
    assert "Actif: Disque B03" in text
    assert "Observation / suite: Pre-alerte" in text


def test_preserves_document_metadata_and_parent():
    rows = build_table_row_documents([make_table()])

    row = rows[0]

    assert row["document_id"] == "SAN-MAN-001"
    assert row["revision"] == "1.1"
    assert row["document_hash"] == "test-hash"
    assert row["page"] == 7
    assert row["parent_element_id"] == "page_0007_table_01"


def test_skips_empty_rows():
    table = make_table()
    table["rows"].append(["", "", "", ""])

    rows = build_table_row_documents([table])

    assert len(rows) == 2


def test_returns_empty_list_for_header_only_table():
    table = make_table()
    table["rows"] = [table["rows"][0]]

    assert build_table_row_documents([table]) == []

def test_preserves_table_headers_in_each_row():
    rows = build_table_row_documents([make_table()])

    expected_headers = [
        "Ticket",
        "Date",
        "Actif",
        "Observation / suite",
    ]

    assert rows[0]["table_headers"] == expected_headers
    assert rows[1]["table_headers"] == expected_headers
