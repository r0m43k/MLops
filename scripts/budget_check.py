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
parser.add_argument("--profile", choices=("budget", "vultr10"), default="budget")
parser.add_argument("--host", action="store_true")
args = parser.parse_args()
path = root / args.env_file
values = dict(line.split("=", 1) for line in path.read_text().splitlines() if line and not line.startswith("#")) if path.exists() else {}
if values.get("MLOPS_PROFILE") != args.profile:
    raise SystemExit(f"Commands require MLOPS_PROFILE={args.profile} in .env. Use bootstrap in a fresh checkout; existing configuration was not changed.")
if args.host:
    checks = {"os": platform.system(), "architecture": platform.machine(), "logical_cpus": os.cpu_count(),
              "disk_free_gib": round(shutil.disk_usage(root).free / 1024**3, 2)}
    issues = []
    if checks["os"] != "Linux" or checks["architecture"].lower() not in ("x86_64", "amd64"):
        issues.append("Target server must run Linux x86_64")
    minimum_cpus = 1 if args.profile == "vultr10" else 2
    if (checks["logical_cpus"] or 0) < minimum_cpus:
        issues.append(f"Target server needs at least {minimum_cpus} logical CPU(s)")
    info = Path("/proc/meminfo")
    if info.exists():
        total_kib = int(next(line.split()[1] for line in info.read_text().splitlines() if line.startswith("MemTotal:")))
        checks["total_ram_gib"] = round(total_kib / 1024**2, 2)
        minimum_gib = 1.75 if args.profile == "vultr10" else 7
        if total_kib < minimum_gib * 1024**2:
            issues.append(f"Reported MemTotal must be at least {minimum_gib} GiB for {args.profile}")
        if args.profile == "vultr10":
            swap_kib = int(next(line.split()[1] for line in info.read_text().splitlines() if line.startswith("SwapTotal:")))
            checks["total_swap_gib"] = round(swap_kib / 1024**2, 2)
            if swap_kib < 3.5 * 1024**2:
                issues.append("Configure at least 4 GiB swap before starting the 2 GB profile")
    mapping = Path("/proc/sys/vm/max_map_count")
    if mapping.exists() and int(mapping.read_text()) < 524288:
        issues.append("Set vm.max_map_count=524288 for Elasticsearch")
    minimum_free_gib = 32 if args.profile == "vultr10" else 40
    if checks["disk_free_gib"] < minimum_free_gib:
        issues.append(f"Less than {minimum_free_gib} GiB free for images/data; check before first deployment")
    print(json.dumps({"checks": checks, "issues": issues}, indent=2))
    if issues:
        raise SystemExit(1)
