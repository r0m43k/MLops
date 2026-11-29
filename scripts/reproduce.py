"""Clone a training task from a model ID and reproduce it through the Agent."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, state_read, write_json

setup()
from clearml import InputModel, Task
parser = argparse.ArgumentParser()
parser.add_argument("--model-id")
args = parser.parse_args()
state = state_read()
model_id = args.model_id or state["models"][state["chosen_version"]]["model_id"]
model = InputModel(model_id=model_id)
source = Task.get_task(task_id=model.task)
assert source.data.script.version_num, "Training task must pin a commit"
original = source.artifacts["result"].get()
clone = Task.clone(source_task=source, name="Reproduce by model ID " + model_id)
Task.enqueue(clone, queue_name="cpu")
print("Reproduction queued:", clone.id, "commit:", source.data.script.version_num, flush=True)
deadline = time.monotonic() + 600
while clone.get_status() not in ("completed", "failed", "stopped", "closed"):
    if time.monotonic() > deadline:
        raise RuntimeError("Reproduction timeout; task remains visible in queue")
    time.sleep(3)
    clone.reload()
assert clone.get_status() == "completed", "Reproduction failed: " + clone.id
result = clone.artifacts["result"].get()
assert result["metadata"]["test_sha256"] == original["metadata"]["test_sha256"]
assert result["metadata"]["parameters"] == original["metadata"]["parameters"]
assert result["metrics"] == original["metrics"], "Reproduced metrics differ"
write_json(ROOT / "evidence/reproduction.json", {"source_model_id": model_id,
           "source_training_task_id": source.id, "reproduction_task_id": clone.id,
           "reproduced_model_id": result["model_id"], "commit": source.data.script.version_num,
           "metrics_identical": True, "test_sha256": result["metadata"]["test_sha256"]})
print(json.dumps(result["metrics"]["test"], indent=2))
