from amazon_ml.data import prepare, review_id


def test_normalized_identity_and_no_leakage():
    assert review_id(" <b>GREAT</b>\n product ") == review_id("great product")
    rows = [{"rating": 1 if i % 2 else 5, "text": f"unique review number {i}"} for i in range(100)]
    rows += [rows[0], {"rating": 3, "text": "neutral"}, {"rating": 5, "text": ""}]
    splits, audit = prepare(rows)
    assert audit["duplicates_removed"] == 1
    assert audit["neutral_removed"] == 1
    assert [len(splits[x]) for x in ("train", "validation", "test")] == [60, 20, 20]
    assert set(splits["train"].review_id).isdisjoint(splits["test"].review_id)
    assert audit == prepare(list(reversed(rows)))[1]


def test_conflicting_labels_removed_before_split():
    rows = [{"rating": 1 if i % 2 else 5, "text": f"review {i}"} for i in range(100)]
    rows += [{"rating": 1, "text": "contradiction"}, {"rating": 5, "text": "contradiction"}]
    splits, audit = prepare(rows)
    assert audit["conflicting_rows_removed"] == 2
    assert all("contradiction" not in set(frame.text) for frame in splits.values())
