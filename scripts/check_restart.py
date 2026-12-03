"""stop -> start -> verify, then check that the IDs in state.json did not change."""
import datetime
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
state_path = root / "evidence/state.json"
before = json.loads(state_path.read_text())
identity_keys = ("raw_v1_id", "raw_v2_id", "prepared_dataset_id", "pipeline_task_id", "serving_task_id", "report_task_id")
started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
started = time.monotonic()
steps = []
for target in ("stop", "start", "verify"):
    print("Checking make " + target, flush=True)
    with (root / "evidence" / ("restart-" + target + ".log")).open("w") as log:
        result = subprocess.run(["make", target], cwd=root, stdout=log, stderr=subprocess.STDOUT)
    steps.append({"command": "make " + target, "exit_code": result.returncode})
    if result.returncode:
        raise RuntimeError("make " + target + " failed; inspect evidence/restart-" + target + ".log")
after = json.loads(state_path.read_text())
assert all(before[key] == after[key] for key in identity_keys), "ClearML IDs changed across restart"
assert before["models"] == after["models"], "Registry models changed"
assert before["serving_release"] == after["serving_release"], "Release changed"
with urllib.request.urlopen("http://localhost:8090/ready", timeout=30) as response:
    ready = json.load(response)
weight = after["serving_release"]["green_weight"]
expected = "blue" if weight == 0 else "green" if weight == 1 else None
if expected:
    assert ready["model_id"] == after["models"][expected]["model_id"], ready
proof = {"started_at": started_at, "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "elapsed_seconds": time.monotonic() - started, "steps": steps, "all_ids_preserved": True,
         "models_preserved": True, "release_preserved": True, "ready": ready, "verified": True}
(root / "evidence/restart.json").write_text(json.dumps(proof, indent=2))
print(json.dumps(proof, indent=2))
