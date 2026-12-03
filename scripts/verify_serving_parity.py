#!/usr/bin/env python3
"""Compare local sklearn predictions with ClearML Serving and check Triton counters."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
import urllib.request

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def fetch(url, body=None):
    request = urllib.request.Request(url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode()


def counters(text):
    result = {}
    for line in text.splitlines():
        match = re.fullmatch(r'nv_inference_request_success\{([^}]+)\}\s+(\S+)', line)
        if match:
            labels = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
            result[labels.get("model", "")] = float(match.group(2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8082")
    parser.add_argument("--metrics-url", default="http://localhost:8002/metrics")
    parser.add_argument("--test-csv", type=Path, default=ROOT / "data/demo/test.csv")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    started = datetime.now(timezone.utc).isoformat()
    with args.test_csv.open() as stream:
        rows = list(csv.DictReader(stream))[:args.count]
    texts = [row["text"] for row in rows]
    if not texts:
        raise ValueError("No held-out test reviews found")
    metadata = {version: json.loads((ROOT / "artifacts" / version / "metadata.json").read_text())
                for version in ("blue", "green")}
    state = json.loads((ROOT / "evidence/state.json").read_text())
    expected_ids = {version: state["models"][version]["model_id"] for version in ("blue", "green")}
    assert metadata["blue"]["test_sha256"] == metadata["green"]["test_sha256"], "Models use different test data"
    # Warm both version endpoints before capturing counters so zero baseline exists.
    for version in ("blue", "green"):
        deadline = time.monotonic() + 120
        while True:
            try:
                response = json.loads(fetch(args.url + "/serve/sentiment/" + version, {"text": texts[0]}))
                assert response["model_version"] == version
                assert response["model_id"] == expected_ids[version]
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
    before = fetch(args.metrics_url)
    results = {}
    for version in ("blue", "green"):
        bundle = ROOT / "artifacts" / version
        vectorizer = joblib.load(bundle / "vectorizer.joblib")
        classifier = joblib.load(bundle / "classifier.joblib")
        local = classifier.predict_proba(vectorizer.transform(texts))[:, 1]
        outcomes = []
        for text, expected in zip(texts, local):
            response = json.loads(fetch(args.url + "/serve/sentiment/" + version, {"text": text}))
            assert response["model_version"] == version, response
            assert response["model_id"] == expected_ids[version], "Serving uses a stale registry model"
            assert response["training_task_id"] == metadata[version]["training_task_id"], "Training lineage differs"
            assert response["prepared_dataset_id"] == metadata[version]["prepared_dataset_id"], "Data lineage differs"
            assert response["prediction"] == int(expected >= .5), response
            delta = abs(response["probability_positive"] - float(expected))
            assert delta < args.tolerance, f"{version} probability mismatch {delta}"
            outcomes.append({"local_probability_positive": float(expected), "absolute_delta": delta,
                             "served": response})
        results[version] = {"samples": len(outcomes), "all_labels_match": True,
                            "max_probability_delta": max(item["absolute_delta"] for item in outcomes),
                            "model_id": outcomes[0]["served"]["model_id"], "outcomes": outcomes}
    after = fetch(args.metrics_url)
    before_counts, after_counts = counters(before), counters(after)
    increments = {}
    for version in ("blue", "green"):
        name = "sentiment_" + version
        increments[name] = after_counts.get(name, 0) - before_counts.get(name, 0)
        assert increments[name] >= len(texts), f"Triton did not record requests for {name}: {increments[name]}"
    directory = ROOT / "evidence"
    directory.mkdir(exist_ok=True)
    (directory / "triton-metrics-before.prom").write_text(before)
    (directory / "triton-metrics-after.prom").write_text(after)
    result = {"started_at": started, "completed_at": datetime.now(timezone.utc).isoformat(),
              "test_sha256": metadata["blue"]["test_sha256"], "test_source": str(args.test_csv),
              "tolerance": args.tolerance, "models": results, "triton_success_increments": increments,
              "verified": True}
    (directory / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"verified": True, "samples_per_model": len(texts),
                      "max_probability_delta": {v: r["max_probability_delta"] for v, r in results.items()},
                      "triton_success_increments": increments}, indent=2))


if __name__ == "__main__":
    main()
