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
    checks["model_" + version] = {"model_id": model.id, "url": model.url, "published": model.published,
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
grafana = os.getenv("GRAFANA_URL", "http://localhost:3000").rstrip("/")
for service, url in {"prometheus": "http://localhost:9090/-/ready", "alertmanager": "http://localhost:9093/-/ready",
                      "grafana": grafana + "/api/health"}.items():
    with urllib.request.urlopen(url, timeout=5) as response:
        assert response.status == 200
    checks[service] = 200
if os.getenv("PUBLIC_HOST") is not None:
    # Server profile: exercise the routes a remote reviewer uses, through Caddy.
    import base64
    import urllib.error

    def public(url, authorized=True, headers=None):
        request = urllib.request.Request(url, headers=headers or {})
        if authorized:
            token = base64.b64encode(f"{os.environ['DEMO_USER']}:{os.environ['DEMO_PASSWORD']}".encode()).decode()
            request.add_header("Authorization", "Basic " + token)
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, b""

    assert public("http://localhost/", authorized=False)[0] == 401, "Landing page must require basic auth"
    routes = {"/": "landing", "/ui/_stcore/health": "streamlit", "/api/health": "gateway",
              "/grafana/api/health": "grafana", "/prometheus/-/ready": "prometheus",
              "/alertmanager/-/ready": "alertmanager", "/notifications": "webhook"}
    for path, name in routes.items():
        status, _ = public("http://localhost" + path)
        assert status == 200, (name, path, status)
    webapp = json.loads(public("http://localhost:8080/configuration.json", authorized=False)[1])
    assert webapp.get("apiBaseUrl") == "/api", webapp
    assert public("http://localhost:8080/api/debug.ping", authorized=False)[0] == 200
    # The Web UI rewrites registered http://localhost:8081/... URLs to /files/... on its own origin
    # and sends the session cookie; the ClearML 2.0 fileserver rejects anonymous downloads.
    model_url = InputModel(model_id=state["models"][state["chosen_version"]]["model_id"]).url
    proxied = model_url.replace("http://localhost:8081", "http://localhost:8080/files", 1)
    assert public(proxied, authorized=False)[0] == 401, "Model files must not be public"
    session_cookie = {"Cookie": "clearml_token_basic=" + Session().token}
    assert public(proxied, authorized=False, headers=session_cookie)[0] == 200, proxied
    checks["public_entry"] = {"basic_auth_required": True, "routes": sorted(routes),
                              "clearml_api_via_webserver": True,
                              "model_file_via_files_proxy": "401 anonymous, 200 with ClearML session"}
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
