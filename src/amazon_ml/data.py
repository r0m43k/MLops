"""Data identity and splitting, independent of ClearML and network access."""
import csv
import hashlib
import html
import re
import tarfile
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
# The course reference (ya.camp.2025-clearml, chapter 4) takes train.csv from
# kaggle.com/datasets/kritanjalijain/amazon-reviews: Amazon Review Polarity (Zhang et al., 2015).
# The fast.ai mirror serves the same original archive without Kaggle credentials.
SOURCE_URL = "https://s3.amazonaws.com/fast-ai-nlp/amazon_review_polarity_csv.tgz"
SOURCE_FILE = "amazon_review_polarity_csv.tgz"
SOURCE_SHA256 = "d2a3ee7a214497a5d1b8eaed7c8d7ba2737de00ada3b0ec46243983efa100361"
# Columns as the reference names them; the CSV files have no header row.
COLUMNS = ("Polarity", "Title", "Review")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def review_id(text):
    canonical = unicodedata.normalize("NFKC", html.unescape(text))
    canonical = re.sub(r"<[^>]*>", " ", canonical)
    canonical = " ".join(canonical.lower().split())
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_source(path, limit=30000):
    """First `limit` rows of train.csv, streamed from the archive (no 1.6 GB extraction).

    Like the reference notebook, versions are consecutive batches of the file; the
    original train.csv is already shuffled, so its head keeps both classes.
    """
    rows = []
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.name.endswith("/train.csv"):
                continue
            # Stream-mode members are not seekable, so TextIOWrapper is not an option.
            # Fields never span lines: the files escape new lines as a literal backslash-n.
            lines = (raw.decode("utf-8") for raw in archive.extractfile(member))
            for line, record in enumerate(csv.reader(lines), 1):
                if len(record) != len(COLUMNS):
                    raise ValueError(f"train.csv line {line}: expected {len(COLUMNS)} fields, got {len(record)}")
                rows.append({"Polarity": int(record[0]), "Title": record[1].strip(),
                             "Review": record[2].strip(), "source_line": line})
                if len(rows) == limit:
                    return rows
            break
    if not rows:
        raise ValueError(f"No train.csv in {path}")
    return rows


def prepare(rows):
    """Labels from Polarity; drop empty, remove conflicting labels, exact normalized dedup."""
    groups = {}
    audit = Counter(raw_rows=len(rows))
    for row in rows:
        polarity = int(row["Polarity"])
        if polarity not in (1, 2):
            audit["invalid_label_removed"] += 1
            continue
        text = str(row["Review"]).strip()
        if not text:
            audit["empty_removed"] += 1
            continue
        item = {"review_id": review_id(text), "polarity": polarity, "label": int(polarity == 2),
                "title": str(row.get("Title", "")).strip(), "text": text,
                "source_line": row.get("source_line")}
        groups.setdefault(item["review_id"], []).append(item)
    clean = []
    for group in groups.values():
        if len({r["label"] for r in group}) > 1:
            audit["conflicting_rows_removed"] += len(group)
            continue
        audit["duplicates_removed"] += len(group) - 1
        clean.append(group[0])
    frame = pd.DataFrame(clean).sort_values("review_id").reset_index(drop=True)
    train, rest = train_test_split(frame, test_size=0.4, stratify=frame.label, random_state=SEED)
    validation, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
    splits = {"train": train, "validation": validation, "test": test}
    for left, right in ((train, validation), (train, test), (validation, test)):
        assert set(left.review_id).isdisjoint(right.review_id), "review leakage"
    audit["unique_rows"] = len(frame)
    return splits, {**dict(audit), "seed": SEED, "split": "stratified 60/20/20",
                    "label_rule": "Polarity 1 -> 0 negative; Polarity 2 -> 1 positive (dataset labels)",
                    "text": "Review only; Title excluded from model and dedup",
                    "dedup": "SHA256(NFKC, HTML-unescaped/stripped, lowercase, collapsed whitespace)",
                    "overlap": {"train_test": 0, "train_validation": 0, "validation_test": 0},
                    "classes": {k: {str(c): int(n) for c, n in v.label.value_counts().items()}
                                for k, v in splits.items()},
                    "test_sha256": hashlib.sha256(test.sort_values("review_id").to_csv(index=False).encode()).hexdigest()}


def save_splits(splits, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.sort_values("review_id").to_csv(folder / (name + ".csv"), index=False)
