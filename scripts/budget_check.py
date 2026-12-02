"""Read-only guards for the budget environment and optional Linux host sizing."""
import argparse
import json
import os
import platform
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--env-file", default=".env")
parser.add_argument("--host", action="store_true")
args = parser.parse_args()
path = root / args.env_file
values = dict(line.split("=", 1) for line in path.read_text().splitlines() if line and not line.startswith("#")) if path.exists() else {}
if values.get("MLOPS_PROFILE") != "budget":
    raise SystemExit("Budget commands require MLOPS_PROFILE=budget in .env. Use bootstrap in a fresh checkout; existing Mac configuration was not changed.")
if args.host:
    checks = {"os": platform.system(), "architecture": platform.machine(), "logical_cpus": os.cpu_count(),
              "disk_free_gib": round(shutil.disk_usage(root).free / 1024**3, 2)}
    issues = []
    if checks["os"] != "Linux" or checks["architecture"].lower() not in ("x86_64", "amd64"):
        issues.append("Target server must run Linux x86_64")
    if (checks["logical_cpus"] or 0) < 2:
        issues.append("Target server needs at least two logical CPUs")
    info = Path("/proc/meminfo")
    if info.exists():
        total_kib = int(next(line.split()[1] for line in info.read_text().splitlines() if line.startswith("MemTotal:")))
        checks["total_ram_gib"] = round(total_kib / 1024**2, 2)
        if total_kib < 7 * 1024**2:
            issues.append("8 GB RAM plan required; reported MemTotal must be at least 7 GiB")
    mapping = Path("/proc/sys/vm/max_map_count")
    if mapping.exists() and int(mapping.read_text()) < 524288:
        issues.append("Set vm.max_map_count=524288 for Elasticsearch")
    if checks["disk_free_gib"] < 40:
        issues.append("Less than 40 GiB free for images/data; review disk capacity before deployment")
    print(json.dumps({"checks": checks, "issues": issues}, indent=2))
    if issues:
        raise SystemExit(1)
