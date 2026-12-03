import io
import tarfile

import pytest

from amazon_ml.data import load_source, prepare, review_id


def rows_of(polarities, prefix="unique review number"):
    return [{"Polarity": polarity, "Title": "title", "Review": f"{prefix} {i}"}
            for i, polarity in enumerate(polarities)]


def test_normalized_identity_and_no_leakage():
    assert review_id(" <b>GREAT</b>\n product ") == review_id("great product")
    rows = rows_of([1 if i % 2 else 2 for i in range(100)])
    rows += [rows[0], {"Polarity": 3, "Title": "", "Review": "unknown class"},
             {"Polarity": 2, "Title": "only a title", "Review": ""}]
    splits, audit = prepare(rows)
    assert audit["duplicates_removed"] == 1
    assert audit["invalid_label_removed"] == 1
    assert audit["empty_removed"] == 1
    assert [len(splits[x]) for x in ("train", "validation", "test")] == [60, 20, 20]
    assert set(splits["train"].review_id).isdisjoint(splits["test"].review_id)
    assert audit == prepare(list(reversed(rows)))[1]


def test_polarity_labels():
    splits, _ = prepare(rows_of([1 if i % 2 else 2 for i in range(100)]))
    for frame in splits.values():
        assert (frame.label == (frame.polarity == 2).astype(int)).all()


def test_conflicting_labels_removed_before_split():
    rows = rows_of([1 if i % 2 else 2 for i in range(100)], prefix="review")
    rows += [{"Polarity": 1, "Title": "", "Review": "contradiction"},
             {"Polarity": 2, "Title": "", "Review": "contradiction"}]
    splits, audit = prepare(rows)
    assert audit["conflicting_rows_removed"] == 2
    assert all("contradiction" not in set(frame.text) for frame in splits.values())


def archive_with(path, train_csv):
    with tarfile.open(path, "w:gz") as archive:
        for name, body in (("amazon_review_polarity_csv/readme.txt", b"readme"),
                           ("amazon_review_polarity_csv/train.csv", train_csv)):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))


def test_load_source_reads_head_of_train_csv(tmp_path):
    path = tmp_path / "source.tgz"
    archive_with(path, b'"2","Great","Works, ""really"" well\\nTwice"\n"1","Bad","Broke"\n"2","Fine","Ok"\n')
    rows = load_source(path, limit=2)
    assert rows == [{"Polarity": 2, "Title": "Great", "Review": 'Works, "really" well\\nTwice', "source_line": 1},
                    {"Polarity": 1, "Title": "Bad", "Review": "Broke", "source_line": 2}]


def test_load_source_rejects_malformed_rows(tmp_path):
    path = tmp_path / "source.tgz"
    archive_with(path, b'"2","only two fields"\n')
    with pytest.raises(ValueError):
        load_source(path)
