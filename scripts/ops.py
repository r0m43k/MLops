import argparse
import json
import os
import signal
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, state_read, is_project_agent


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status


parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["wait-server", "wait-app", "status", "agent-stop", "quality-file"])
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
setup()
if args.command == "agent-stop":
    path = ROOT / "evidence/agent.pid"
    if path.exists():
        try:
            pid = int(path.read_text())
            if is_project_agent(pid):
                os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, ValueError):
            pass
        path.unlink()
elif args.command == "quality-file":
    import pandas as pd
    frame = pd.read_csv(ROOT / "data/demo/test.csv", keep_default_na=False)
    # Sample without changing class prevalence. Only respect the API size limit.
    frame = frame[frame.text.str.len() <= 10000]
    frame = frame.sample(n=min(200, len(frame)), random_state=args.seed)
    frame[["review_id", "text", "label"]].to_json(ROOT / "data/demo/labeled.jsonl", orient="records", lines=True)
    print("Ground truth: frozen test ratings mapped to labels; prepared Dataset", state_read()["prepared_dataset_id"])
elif args.command.startswith("wait-"):
    url = "http://localhost:8008/debug.ping" if args.command == "wait-server" else "http://localhost:8090/ready"
    urls = [url]
    if args.command == "wait-app" and os.getenv("MLOPS_PROFILE") == "vultr10":
        # On one CPU, inference can be ready minutes before Grafana finishes
        # its cold start. start must await every interface used by verify.
        urls += ["http://localhost:8501/_stcore/health", "http://localhost:9090/-/ready",
                 "http://localhost:9093/-/ready", "http://localhost:3000/api/health",
                 "http://localhost:8091/health"]
    deadline = time.monotonic() + int(os.getenv("MLOPS_READY_TIMEOUT", "180"))
    while True:
        pending = []
        for target in urls:
            try:
                if get(target) != 200:
                    pending.append(target)
            except Exception:
                pending.append(target)
        if not pending:
            print("Ready", ", ".join(urls))
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("Readiness timeout: " + ", ".join(pending))
        time.sleep(2)
else:
    pidfile = ROOT / "evidence/agent.pid"
    print("Agent", "running" if pidfile.exists() and is_project_agent(int(pidfile.read_text())) else "stopped")
    for name, url in {"ClearML": "http://localhost:8008/debug.ping", "Web UI": "http://localhost:8080",
                      "Triton": "http://localhost:8000/v2/health/ready", "Serving": "http://localhost:8082/openapi.json",
                      "Gateway": "http://localhost:8090/ready", "Streamlit": "http://localhost:8501/_stcore/health",
                      "Prometheus": "http://localhost:9090/-/ready", "Alertmanager": "http://localhost:9093/-/ready",
                      "Grafana": "http://localhost:3000/api/health"}.items():
        try:
            print(name, get(url), url)
        except Exception as exc:
            print(name, "unavailable", str(exc))
    state = state_read()
    print(json.dumps({k: state.get(k) for k in ("raw_v1_id", "raw_v2_id", "prepared_dataset_id", "pipeline_task_id",
                     "serving_task_id", "report_task_id", "chosen_version", "comparison", "serving_release")}, indent=2))
