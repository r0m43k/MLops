"""Execute the same real release/rollback commands used in the defense."""
import datetime
import json
import subprocess
import argparse
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--makefile", help="Makefile.budget or Makefile.vultr10 for a dedicated profile")
args = parser.parse_args()
steps = [("blue-green baseline", ["release", "VERSION=blue"]),
         ("canary 10%", ["canary", "GREEN=0.1"]),
         ("canary 50%", ["canary", "GREEN=0.5"]),
         ("blue-green green", ["release", "VERSION=green"]),
         ("rollback", ["rollback"]),
         ("restore chosen green", ["release", "VERSION=green"])]
results = []
for label, arguments in steps:
    command = ["make"] + (["-f", args.makefile] if args.makefile else []) + arguments
    print(label, flush=True)
    result = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (root / "evidence" / (label.replace(" ", "-").replace("%", "pct") + ".log")).write_text(result.stdout)
    if result.returncode:
        print(result.stdout)
        raise RuntimeError("Rollout failed at " + label)
    proof = json.loads((root / "evidence/serving-verification.json").read_text())
    results.append({"step": label, "command": " ".join(command), "observed": proof["observed"],
                    "at": proof["at"], "model_ids": sorted({r["model_id"] for r in proof["responses"]})})
    print(results[-1], flush=True)
(root / "evidence/rollout.json").write_text(json.dumps({"completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                                       "steps": results, "verified": True}, indent=2))
