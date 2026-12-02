"""Fail on missing real evidence. Does not infer success from configuration files."""
import datetime
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, state_read, write_json

setup()
from clearml import Dataset, InputModel, Task
state = state_read()
checks = {}
from clearml.backend_api.session import Session
workers = Session().send_request("workers", "get_all", version="2.9", json={}).json()
assert workers["meta"]["result_code"] == 200
live = workers["data"]["workers"]
worker_id = os.getenv("CLEARML_WORKER_ID", "mac-cpu-worker")
assert any(worker["id"] == worker_id and any(q["name"] == "cpu" for q in worker.get("queues", []))
           for worker in live), "Agent is not connected to queue cpu"
checks["agent"] = {"worker": worker_id, "queue": "cpu", "connected": True}
for name, node in state["pipeline_nodes"].items():
    task = Task.get_task(task_id=node["task_id"])
    assert task.get_status() == "completed", (name, task.get_status())
    assert task.data.script.version_num, (name, "unpinned commit")
    runtime = task.artifacts["environment"].get()
    assert runtime["git_commit"] == task.data.script.version_num, (name, "commit mismatch")
    checks["pipeline_" + name] = {"task_id": task.id, "status": task.get_status(),
                                 "commit": runtime["git_commit"], "worker": task.data.last_worker}
assert state["raw_v1_id"] in Dataset.get(dataset_id=state["raw_v2_id"]).get_dependency_graph()[state["raw_v2_id"]]
assert state["data_audit"]["overlap"] == {"train_test": 0, "train_validation": 0, "validation_test": 0}
assert state["models"]["blue"]["metadata"]["test_sha256"] == state["models"]["green"]["metadata"]["test_sha256"]
for version, entry in state["models"].items():
    model = InputModel(model_id=entry["model_id"])
    assert model.url.startswith("http://localhost:8081/"), model.url
    assert model.task == entry["training_task_id"]
    checks["model_" + version] = {"model_id": model.id, "url": model.url,
                                  "test_macro_f1": entry["metrics"]["test"]["macro_f1"]}
with urllib.request.urlopen("http://localhost:8090/ready", timeout=30) as response:
    checks["gateway"] = json.load(response)
parity = json.loads((ROOT / "evidence/parity.json").read_text())
assert parity["verified"]
for version in ("blue", "green"):
    assert parity["models"][version]["model_id"] == state["models"][version]["model_id"]
checks["parity"] = parity
assert (ROOT / "evidence/ui-flow.json").exists()
checks["ui"] = json.loads((ROOT / "evidence/ui-flow.json").read_text())
for service, url in {"prometheus": "http://localhost:9090/-/ready", "alertmanager": "http://localhost:9093/-/ready",
                      "grafana": "http://localhost:3000/api/health"}.items():
    with urllib.request.urlopen(url, timeout=5) as response:
        assert response.status == 200
    checks[service] = 200
with urllib.request.urlopen("http://localhost:8091/notifications", timeout=5) as response:
    notifications = json.load(response)
delivered = {}
for entry in notifications:
    for alert in entry["payload"].get("alerts", []):
        if alert.get("labels", {}).get("alertname") == "SentimentDemoThresholdBreach":
            key = (alert.get("fingerprint"), alert.get("startsAt"))
            delivered.setdefault(key, set()).add(alert.get("status", entry["payload"]["status"]))
assert any({"firing", "resolved"}.issubset(statuses) for statuses in delivered.values()), "Missing matched delivered firing/resolved pair"
checks["notifications"] = "delivered firing and resolved; full payloads in evidence/notifications.jsonl"
checks["report_task_id"] = state["report_task_id"]
checks["data_audit"] = state["data_audit"]
write_json(ROOT / "evidence/verification.json", {"checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                                "checks": checks, "result": "passed",
                                                "criterion_10": "mock defense requires student answers"})
print("PASS: real Dataset lineage, queued task commits/workers, registry uploads, API, UI, monitoring and notifications.")
