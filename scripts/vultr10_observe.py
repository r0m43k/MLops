"""Record a local stress cgroup; the observer itself must remain outside it."""
import argparse
import datetime
import json
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cgroup", default="/host-cgroup/mlops-vultr10-test")
parser.add_argument("--output", default="evidence/vultr10-cgroup.jsonl")
parser.add_argument("--seconds", type=int, default=3600)
args = parser.parse_args()
group = Path(args.cgroup)
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
deadline = time.monotonic() + args.seconds
with output.open("a", buffering=1) as stream:
    while time.monotonic() < deadline and group.exists():
        sample = {"at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        phase = Path("evidence/vultr10-phase.txt")
        sample["phase"] = phase.read_text().strip() if phase.exists() else "startup"
        for filename in ("memory.current", "memory.peak", "memory.max", "memory.swap.current", "memory.swap.peak", "memory.swap.max", "memory.events", "cpu.max", "cpu.stat", "memory.pressure"):
            path = group / filename
            if path.exists():
                sample[filename] = path.read_text().strip()
        sample["vm_meminfo"] = {line.split(":")[0]: line.split(":")[1].strip() for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"))}
        stream.write(json.dumps(sample) + "\n")
        time.sleep(2)
