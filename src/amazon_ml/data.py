"""Data identity and splitting, independent of ClearML and network access."""
import gzip
import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42


def review_id(text):
    canonical = unicodedata.normalize("NFKC", html.unescape(text))
    canonical = re.sub(r"<[^>]*>", " ", canonical)
    canonical = " ".join(canonical.lower().split())
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_source(path, limit=30000):
    """Deterministic reservoir sample; no rating-dependent cherry-picking."""
    rng = random.Random(SEED)
    selected = []
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            item = {"rating": int(row["overall"]),
                    "text": str(row.get("reviewText", "")).strip(),
                    "summary": str(row.get("summary", "")).strip(),
                    "asin": row.get("asin"), "source_line": count}
            if len(selected) < limit:
                selected.append(item)
            else:
                index = rng.randrange(count)
                if index < limit:
                    selected[index] = item
    rng.shuffle(selected)
    return selected, count


def prepare(rows):
    """Drop neutrals/empty, remove conflicting labels, exact normalized dedup."""
    groups = {}
    audit = Counter(raw_rows=len(rows))
    for row in rows:
        if row["rating"] == 3:
            audit["neutral_removed"] += 1
            continue
        if not row["text"].strip():
            audit["empty_removed"] += 1
            continue
        item = dict(row, label=int(row["rating"] >= 4), review_id=review_id(row["text"]))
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
                    "label_rule": "1,2 -> 0 negative; 4,5 -> 1 positive; 3 excluded",
                    "text": "reviewText only; summary excluded from model and dedup",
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
