from colmo.data.splits import normalize_split_input_row


def test_legacy_qasper_row_normalizes_for_manifest_hashing():
    row = normalize_split_input_row(
        {
            "id": "paper_q",
            "question": "What?",
            "document": "Paper text",
            "document_id": "paper",
            "answer": "This",
        }
    )
    assert row["task_id"] == "paper_q"
    assert row["documents"][0]["document_id"] == "paper"
    assert row["reference_answer"] == "This"
