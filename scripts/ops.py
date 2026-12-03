import argparse
import json
import os
import signal
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, state_read, is_project_agent, agent_unit, agent_unit_active, agent_unit_control


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status


def endpoints():
    """Host-side health URLs; Streamlit and Grafana may be served under a path prefix."""
    streamlit = os.getenv("STREAMLIT_URL", "http://localhost:8501").rstrip("/")
    grafana = os.getenv("GRAFANA_URL", "http://localhost:3000").rstrip("/")
    urls = {"ClearML": "http://localhost:8008/debug.ping", "Web UI": "http://localhost:8080",
            "Triton": "http://localhost:8000/v2/health/ready", "Serving": "http://localhost:8082/openapi.json",
            "Gateway": "http://localhost:8090/ready", "Streamlit": streamlit + "/_stcore/health",
            "Prometheus": "http://localhost:9090/-/ready", "Alertmanager": "http://localhost:9093/-/ready",
            "Grafana": grafana + "/api/health", "Webhook": "http://localhost:8091/health"}
    if os.getenv("PUBLIC_HOST") is not None:
        # Server profile: Caddy publishes the landing page on :80 and ClearML on :8080.
        urls["Public entry"] = "http://localhost/healthz"
    return urls


def wait(urls):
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
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Readiness timeout: " + ", ".join(pending))
        time.sleep(2)


def delivered_alert_pair():
    """True when the webhook received both firing and resolved for one demo alert."""
    with urllib.request.urlopen("http://localhost:8091/notifications", timeout=5) as response:
        notifications = json.load(response)
    delivered = {}
    for entry in notifications:
        for alert in entry["payload"].get("alerts", []):
            if alert.get("labels", {}).get("alertname") == "SentimentDemoThresholdBreach":
                key = (alert.get("fingerprint"), alert.get("startsAt"))
                delivered.setdefault(key, set()).add(alert.get("status", entry["payload"]["status"]))
    return any({"firing", "resolved"}.issubset(statuses) for statuses in delivered.values())


parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["wait-server", "wait-app", "wait-alerts", "status", "agent-stop",
                                        "quality-file", "urls"])
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
setup()
unit = agent_unit()
if args.command == "agent-stop":
    if unit:
        agent_unit_control("stop", unit)
        sys.exit(0)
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
    print("Ground truth: Polarity labels of the frozen test split; prepared Dataset", state_read()["prepared_dataset_id"])
elif args.command == "wait-server":
    wait(["http://localhost:8008/debug.ping"])
elif args.command == "wait-app":
    urls = ["http://localhost:8090/ready"]
    if os.getenv("MLOPS_PROFILE") == "vultr10":
        # On one CPU, inference can be ready minutes before Grafana finishes
        # its cold start. start must await every interface used by verify.
        found = endpoints()
        urls += [found[name] for name in ("Streamlit", "Prometheus", "Alertmanager", "Grafana", "Webhook",
                                          "Public entry", "Web UI") if name in found]
    wait(urls)
elif args.command == "urls":
    host = os.getenv("PUBLIC_HOST") or "<server-ip>"
    print(f"Landing page, Streamlit, API, Grafana, Prometheus: http://{host}/")
    print(f"  login: {os.getenv('DEMO_USER')} / DEMO_PASSWORD from .env")
    print(f"ClearML Web UI: http://{host}:8080/")
    print(f"  login: {os.getenv('CLEARML_UI_USER')} / CLEARML_UI_PASSWORD from .env")
    print(f"Deployment progress (no login): http://{host}/status")
elif args.command == "wait-alerts":
    # Prometheus evaluates every 15 s and the demo alert lasts 45 s; Alertmanager then
    # delivers firing and resolved to the webhook. Allow for a slow single-CPU host.
    deadline = time.monotonic() + 300
    while not delivered_alert_pair():
        if time.monotonic() >= deadline:
            raise RuntimeError("Webhook has no firing+resolved pair for SentimentDemoThresholdBreach yet")
        time.sleep(5)
    print("Alertmanager delivered firing and resolved notifications to the webhook")
else:
    if unit:
        print("Agent", "running" if agent_unit_active(unit) else "stopped", "(systemd unit " + unit + ")")
    else:
        pidfile = ROOT / "evidence/agent.pid"
        print("Agent", "running" if pidfile.exists() and is_project_agent(int(pidfile.read_text())) else "stopped")
    for name, url in endpoints().items():
        try:
            print(name, get(url), url)
        except Exception as exc:
            print(name, "unavailable", str(exc))
    state = state_read()
    print(json.dumps({k: state.get(k) for k in ("raw_v1_id", "raw_v2_id", "prepared_dataset_id", "pipeline_task_id",
                     "serving_task_id", "report_task_id", "chosen_version", "comparison", "serving_release")}, indent=2))
