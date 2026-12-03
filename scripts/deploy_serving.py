#!/usr/bin/env python3
"""Register immutable ClearML models and change the real Serving router.

Usage: init; register --version blue --model-id ID; release --green-weight 0.1
Changing weights is asynchronous. verify waits for the serving process to reload.
"""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "evidence/state.json"


def load_env():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(**updates):
    current = state()
    current.update(updates)
    STATE.parent.mkdir(exist_ok=True)
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(current, indent=2) + "\n")
    temporary.replace(STATE)


def cli(*args, service_id=None):
    command = [sys.executable, "-m", "clearml_serving", "--yes"]
    if service_id:
        command += ["--id", service_id]
    command += list(args)
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=240)
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"ClearML Serving CLI failed with exit code {result.returncode}")
    return result.stdout


def service_id():
    value = os.environ.get("CLEARML_SERVING_TASK_ID") or state().get("serving_task_id")
    if not value:
        raise RuntimeError("Run deploy_serving.py init first")
    return value


def set_env_value(key, value):
    path = ROOT / ".env"
    lines = path.read_text().splitlines() if path.exists() else []
    new_line = f"{key}={value}"
    matches = [i for i, line in enumerate(lines) if line.startswith(key + "=")]
    if matches:
        lines[matches[0]] = new_line
    else:
        lines.append(new_line)
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o600)
    os.environ[key] = str(value)


def init(args):
    sid = os.environ.get("CLEARML_SERVING_TASK_ID") or state().get("serving_task_id")
    if not sid:
        output = cli("create", "--name", "Amazon Reviews CPU Serving", "--project", args.project)
        match = re.search(r"New Serving Service created: id=([a-f0-9]+)", output)
        if not match:
            raise RuntimeError("Could not parse real ClearML Serving service ID")
        sid = match.group(1)
    set_env_value("CLEARML_SERVING_TASK_ID", sid)
    save_state(serving_task_id=sid)
    cli("config", "--triton-grpc-server", "triton:8001", service_id=sid)
    print(json.dumps({"serving_task_id": sid}))


def register(args):
    bundle = ROOT / "artifacts" / args.version
    metadata = json.loads((bundle / "metadata.json").read_text())
    model = args.model_id or metadata.get("clearml_model_id") or metadata.get("model_id")
    if not model:
        entry = state().get("models", {}).get(args.version, {})
        model = entry.get("model_id") or entry.get("clearml_model_id")
    if not model:
        raise RuntimeError("Provide --model-id of the registered ClearML ONNX model package")
    from clearml import InputModel
    registered = InputModel(model)
    if not registered.url or registered.url.startswith("file:"):
        raise RuntimeError(f"Model {model} is not uploaded to shared storage: {registered.url}. "
                           "Set OutputModel upload_uri to CLEARML_FILES_HOST and upload the package.")
    if not registered.published:
        # As in the course flow: only a published (immutable) registry model goes to Serving.
        # publish_task=False keeps the training task "completed", as the pipeline recorded it.
        from clearml.backend_api.session.client import APIClient
        APIClient().models.set_ready(model=model, publish_task=False)
    import joblib
    vectorizer = joblib.load(bundle / "vectorizer.joblib")
    features = len(vectorizer.get_feature_names_out())
    input_name = metadata.get("input_name", "features")
    output_name = metadata.get("output_name", "probabilities")
    # Whole directory model packages preserve model.onnx. No GPU is requested.
    # Input/output tensor names/dimensions are provided via CLI to support old helpers.
    config = ROOT / "evidence" / f"triton-{args.version}.pbtxt"
    # The old helper infers platform from the registry framework. Repeating it
    # in a text auxiliary config creates an invalid duplicate protobuf field.
    auxiliary = ('default_model_filename: "model.onnx"\n'
                 'max_batch_size: 0\n'
                 'instance_group [{ kind: KIND_CPU count: 1 }]\n')
    if os.getenv("MLOPS_PROFILE") in ("budget", "vultr10"):
        # ONNX Runtime manages its own thread pools independently of BLAS/OMP.
        auxiliary += ('parameters { key: "intra_op_thread_count" value { string_value: "1" } }\n'
                      'parameters { key: "inter_op_thread_count" value { string_value: "1" } }\n')
    config.write_text(auxiliary)
    cli("model", "add", "--engine", "triton", "--endpoint", "sentiment", "--version", args.version,
        "--model-id", model, "--preprocess", str(ROOT / "services/serving/preprocess.py"),
        "--input-name", input_name, "--input-type", "float32", "--input-size", json.dumps([-1, features]),
        "--output-name", output_name, "--output-type", "float32", "--output-size", "[-1,2]",
        "--aux-config", str(config), service_id=service_id())
    deployments = state().get("serving_models", {})
    deployments[args.version] = {"model_id": model, "features": features,
                               "endpoint": f"sentiment/{args.version}"}
    save_state(serving_models=deployments)


def release(args):
    weight = args.green_weight
    if not 0 <= weight <= 1:
        raise ValueError("--green-weight must be between 0 and 1")
    if args.strategy == "blue-green" and weight not in (0, 1):
        raise ValueError("Blue-green uses --green-weight 0 or 1")
    cli("model", "canary", "--endpoint", "sentiment", "--weights", str(1-weight), str(weight),
        "--input-endpoints", "sentiment/blue", "sentiment/green", service_id=service_id())
    record = {"at": dt.datetime.now(dt.timezone.utc).isoformat(), "strategy": args.strategy,
              "blue_weight": 1-weight, "green_weight": weight, "serving_task_id": service_id()}
    with (ROOT / "evidence/releases.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    save_state(serving_release=record)
    print("Configuration saved. Inference reloads every ~3 seconds; verify observed versions before claiming a switch.")


def verify(args):
    deadline = time.monotonic() + args.timeout
    desired_weight = args.green_weight
    if desired_weight is None and args.expected:
        desired_weight = 1.0 if args.expected == "green" else 0.0
    if desired_weight is None:
        desired_weight = state().get("serving_release", {}).get("green_weight")
    if desired_weight is not None and not 0 <= desired_weight <= 1:
        raise ValueError("--green-weight must be between 0 and 1")
    if args.requests < 1:
        raise ValueError("--requests must be positive")
    # A configuration write acknowledges control-plane storage, not worker reload.
    # Wait two configured 3-second poll cycles, then inspect actual data-plane output.
    time.sleep(6)
    results = []
    last_error = None
    known_ids = {version: item["model_id"] for version, item in state().get("models", {}).items()}
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(args.url.rstrip("/") + "/serve/sentiment",
                json.dumps({"text": args.text}).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=15) as response:
                result = json.load(response)
            observed_version = result.get("model_version")
            if observed_version not in ("blue", "green"):
                raise RuntimeError(f"Unknown model_version: {observed_version}")
            if known_ids.get(observed_version) and result.get("model_id") != known_ids[observed_version]:
                raise RuntimeError(f"Stale model ID for {observed_version}: {result.get('model_id')}")
            if args.expected and result.get("model_version") != args.expected:
                results = []
                time.sleep(1)
                continue
            results.append(result)
            if len(results) >= args.requests:
                summary = {"observed": {v: sum(r["model_version"] == v for r in results)
                                        for v in sorted({r["model_version"] for r in results})},
                           "responses": results, "at": dt.datetime.now(dt.timezone.utc).isoformat()}
                green_count = summary["observed"].get("green", 0)
                ratio = green_count / len(results)
                valid = True
                tolerance = None
                if desired_weight is not None:
                    if desired_weight in (0.0, 1.0):
                        valid = ratio == desired_weight
                    else:
                        tolerance = 3.5 * math.sqrt(desired_weight * (1-desired_weight) / len(results)) + .02
                        valid = 0 < green_count < len(results) and abs(ratio-desired_weight) <= tolerance
                observation = {"at": summary["at"], "desired_green_weight": desired_weight,
                               "observed": summary["observed"], "requests": len(results),
                               "observed_green_fraction": ratio, "proportion_tolerance": tolerance,
                               "model_ids": {v: next(r["model_id"] for r in results if r["model_version"] == v)
                                             for v in summary["observed"]}, "accepted": valid}
                with (ROOT / "evidence/rollout-observations.jsonl").open("a") as stream:
                    stream.write(json.dumps(observation) + "\n")
                if not valid:
                    last_error = f"Observed distribution has not converged: {observation}"
                    results = []
                    time.sleep(3)
                    continue
                summary.update({"desired_green_weight": desired_weight,
                                "observed_green_fraction": ratio, "proportion_tolerance": tolerance})
                (ROOT / "evidence/serving-verification.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(json.dumps({"observed": summary["observed"], "sample_response": results[0],
                                  "desired_green_weight": desired_weight, "accepted": True,
                                  "at": summary["at"], "evidence": "evidence/serving-verification.json"}, indent=2))
                return
        except Exception as exc:
            last_error = str(exc)
            time.sleep(1)
    raise RuntimeError(f"Serving verification timed out. Last error={last_error}; responses={results[-2:]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--project", default="MLOps Amazon")
    p.set_defaults(func=init)
    p = sub.add_parser("register")
    p.add_argument("--version", choices=["blue", "green"], required=True)
    p.add_argument("--model-id")
    p.set_defaults(func=register)
    p = sub.add_parser("release")
    p.add_argument("--strategy", choices=["blue-green", "canary"], default="canary")
    p.add_argument("--green-weight", type=float, required=True)
    p.set_defaults(func=release)
    p = sub.add_parser("status")
    p.set_defaults(func=lambda args: cli("model", "list", service_id=service_id()))
    p = sub.add_parser("verify")
    p.add_argument("--url", default="http://localhost:8082")
    p.add_argument("--expected", choices=["blue", "green"])
    p.add_argument("--green-weight", type=float, help="Wait for the actual observed routing distribution")
    p.add_argument("--requests", type=int, default=20)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--text", default="This product is excellent. I love it.")
    p.set_defaults(func=verify)
    args = parser.parse_args()
    load_env()
    args.func(args)


if __name__ == "__main__":
    main()
