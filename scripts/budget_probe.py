"""Record real container usage and limits; never treats configured caps as usage."""
import datetime
import json
import re
import platform
import argparse
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", choices=("budget", "vultr10"), default="budget")
args = parser.parse_args()
project = "mlops-amazon-" + args.profile
required = {"redis", "mongo", "elasticsearch", "fileserver", "apiserver", "webserver", "triton", "inference",
            "gateway", "ui", "webhook", "prometheus", "alertmanager", "grafana"}
if args.profile == "vultr10":
    required.add("caddy")  # public entry


def command(*args):
    return subprocess.check_output(args, cwd=root, text=True)


def size(value):
    match = re.fullmatch(r"([0-9.]+)([KMGT]?i?B)", value.strip())
    assert match, value
    number, unit = match.groups()
    power = {"B": 0, "kB": 1, "KB": 1, "KiB": 1, "MB": 2, "MiB": 2, "GB": 3, "GiB": 3, "TB": 4, "TiB": 4}[unit]
    return float(number) * (1024 if "i" in unit else 1000) ** power


ids = command("docker", "ps", "-q", "--filter", "label=com.docker.compose.project=" + project).split()
assert ids, f"{args.profile} project is not running; profile remains implemented, not runtime verified"
containers = json.loads(command("docker", "inspect", *ids))
stats = [json.loads(line) for line in command("docker", "stats", "--no-stream", "--format", "{{json .}}", *ids).splitlines()]
by_name = {item["Name"]: item for item in stats}
rows = []
for container in containers:
    service = container["Config"]["Labels"]["com.docker.compose.service"]
    state = container["State"]
    assert state["Running"] and not state["OOMKilled"], (service, state["Status"])
    assert state.get("Health", {}).get("Status", "healthy") == "healthy", (service, "unhealthy")
    name = container["Name"].lstrip("/")
    stat = by_name[name]
    rows.append({"service": service, "name": name, "memory_limit_bytes": container["HostConfig"]["Memory"],
                 "current_memory_bytes": size(stat["MemUsage"].split("/")[0]), "cpu_percent": stat["CPUPerc"],
                 "pids": stat["PIDs"], "oom_killed": state["OOMKilled"], "restarts": container["RestartCount"],
                 "image": container["Config"]["Image"]})
assert {row["service"] for row in rows} == required
assert all(row["memory_limit_bytes"] > 0 for row in rows)
engine = json.loads(command("docker", "info", "--format", "{{json .}}"))
proof = {"checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "project": project,
         "services": rows, "total_configured_memory_bytes": sum(row["memory_limit_bytes"] for row in rows),
         "total_current_container_memory_bytes": sum(row["current_memory_bytes"] for row in rows),
         "measurement_scope": "Docker containers only; current snapshot, not a peak or host Agent RSS",
         "client": {"system": platform.system(), "machine": platform.machine()},
         "engine": {key: engine.get(key) for key in ("OperatingSystem", "Architecture", "MemTotal", "NCPU")},
         "billing_scope": "Provider, paid resources and invoice are not inferred from Docker stats"}
(root / f"evidence/{args.profile}-resources.json").write_text(json.dumps(proof, indent=2))
print(json.dumps({key: value for key, value in proof.items() if key != "services"}, indent=2))
