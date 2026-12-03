#!/usr/bin/env python3
"""Small client for the demo: predict, load, quality, alert. Saves responses to evidence/."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def request(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    started = time.perf_counter()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=40) as response:
            return {"status": response.status, "response": json.load(response), "latency_seconds": time.perf_counter() - started}
    except urllib.error.HTTPError as error:
        return {"status": error.code, "error": error.read().decode("utf-8"), "latency_seconds": time.perf_counter() - started}
    except (urllib.error.URLError, TimeoutError) as error:
        return {"status": 0, "error": str(error), "latency_seconds": time.perf_counter() - started}


def save(name, result, directory):
    path = Path(directory) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="http://127.0.0.1:8090")
    parser.add_argument("--evidence", default="evidence")
    subs = parser.add_subparsers(dest="command", required=True)
    predict = subs.add_parser("predict")
    predict.add_argument("text")
    load = subs.add_parser("load")
    load.add_argument("--requests", type=int, default=100)
    load.add_argument("--concurrency", type=int, default=4)
    load.add_argument("--text", default="The product arrived quickly and works perfectly.")
    quality = subs.add_parser("quality")
    quality.add_argument("test_file", type=Path, help="Prepared held-out CSV or JSONL with text,label,review_id")
    quality.add_argument("--limit", type=int, default=100)
    quality.add_argument("--warmup-seconds", type=int, default=10)
    alert = subs.add_parser("alert")
    alert.add_argument("--seconds", type=int, default=60)
    alert.add_argument("--off", action="store_true")
    notifications = subs.add_parser("notifications")
    notifications.add_argument("--webhook", default="http://127.0.0.1:8091")
    monitoring = subs.add_parser("monitoring")
    monitoring.add_argument("--prometheus", default="http://127.0.0.1:9090")
    args = parser.parse_args()
    started_at = datetime.now(timezone.utc).isoformat()
    if args.command == "predict":
        result = request(args.gateway + "/predict", {"text": args.text})
    elif args.command == "load":
        if args.requests < 1 or args.concurrency < 1:
            parser.error("requests and concurrency must be positive")
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            outcomes = list(pool.map(lambda _: request(args.gateway + "/predict", {"text": args.text}), range(args.requests)))
        elapsed = time.perf_counter() - started
        latencies = sorted(item["latency_seconds"] for item in outcomes)
        versions = Counter(item.get("response", {}).get("model_version", "error") for item in outcomes)
        result = {"requests": len(outcomes), "concurrency": args.concurrency, "elapsed_seconds": elapsed, "requests_per_second": len(outcomes) / elapsed, "errors": sum(item["status"] != 200 for item in outcomes), "p95_seconds": latencies[math.ceil(.95 * len(latencies)) - 1], "versions": dict(versions), "outcomes": outcomes}
    elif args.command == "quality":
        source_hash = hashlib.sha256(args.test_file.read_bytes()).hexdigest()
        if args.test_file.suffix.lower() == ".csv":
            with args.test_file.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))[:args.limit]
        else:
            rows = [json.loads(line) for line in args.test_file.read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
        if not rows:
            parser.error("test file has no examples")
        # Establish metric series before the next scrape. A retry is deduplicated.
        first = rows[0]
        source = f"{args.test_file.name}:sha256:{source_hash}"
        warmup = request(args.gateway + "/evaluate", {"text": first["text"], "label": int(first["label"]), "sample_id": str(first.get("id", first.get("review_id", "row-0"))), "label_source": source})
        time.sleep(max(0, args.warmup_seconds))
        outcomes = [request(args.gateway + "/evaluate", {"text": row["text"], "label": int(row["label"]), "sample_id": str(row.get("id", row.get("review_id", f"row-{index}"))), "label_source": source}) for index, row in enumerate(rows)]
        scored = [item["response"] for item in outcomes if item["status"] == 200]
        warmup_counted = warmup.get("response", {}).get("quality_counted", False)
        result = {"label_source": source, "submitted": len(rows), "successful": len(scored), "new_quality_samples": int(warmup_counted) + sum(item["quality_counted"] for item in scored), "warmup": warmup, "accuracy_in_this_run": sum(item["correct"] for item in scored) / len(scored) if scored else None, "prometheus_window": "5m rolling; unique samples per model, since process start; first counter sample is baseline", "outcomes": outcomes}
    elif args.command == "alert":
        result = request(args.gateway + "/demo/alert", {"enabled": not args.off, "duration_seconds": args.seconds})
    elif args.command == "notifications":
        result = request(args.webhook + "/notifications")
    else:
        queries = {
            "request_rate_2m": 'sum(rate(sentiment_requests_total{route!="/ready"}[2m]))',
            "error_ratio_2m": 'sum(rate(sentiment_requests_total{outcome="error",route!="/ready"}[2m])) / clamp_min(sum(rate(sentiment_requests_total{route!="/ready"}[2m])), 0.001)',
            "p95_seconds_2m": 'histogram_quantile(0.95, sum by (le) (rate(sentiment_request_duration_seconds_bucket{route!="/ready"}[2m])))',
            "labeled_accuracy_5m": 'sum by (model_version, model_id) (increase(sentiment_labeled_total{correct="true"}[5m])) / sum by (model_version, model_id) (increase(sentiment_labeled_total[5m]))',
            "labeled_samples_5m": 'sum by (model_version, model_id) (increase(sentiment_labeled_total[5m]))',
            "labeled_macro_f1_5m": 'sentiment:macro_f1_5m',
            "triton_inference_success": 'nv_inference_request_success',
            "demo_threshold_breach": 'sentiment_demo_threshold_breach',
        }
        result = {name: {"promql": query, "measurement": request(args.prometheus + "/api/v1/query?" + urllib.parse.urlencode({"query": query}))} for name, query in queries.items()}
    save(args.command + ".json", {"started_at": started_at, "completed_at": datetime.now(timezone.utc).isoformat(), "result": result}, args.evidence)
    if args.command == "monitoring" and any(item["measurement"]["status"] != 200 or item["measurement"].get("response", {}).get("status") != "success" for item in result.values()):
        raise SystemExit(1)
    if result.get("status", 200) != 200 or result.get("errors", 0) or (args.command == "quality" and result["successful"] != result["submitted"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
