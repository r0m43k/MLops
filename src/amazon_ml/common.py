import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def setup():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ.setdefault("CLEARML_LOG_MODEL", "false")
    return os.getenv("CLEARML_PROJECT", "MLOps Amazon")


def state_read():
    path = ROOT / "evidence/state.json"
    return json.loads(path.read_text()) if path.exists() else {}


def state_update(**items):
    state = state_read()
    state.update(items)
    path = ROOT / "evidence/state.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    return state


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def agent_unit():
    """systemd unit of the Agent on a server deployment (empty on the Mac profile)."""
    return os.getenv("MLOPS_AGENT_UNIT", "").strip()


def agent_unit_active(unit):
    return subprocess.run(["systemctl", "is-active", "--quiet", unit]).returncode == 0


def agent_unit_control(action, unit):
    """deploy/vultr/setup.sh grants the project user exactly these sudo rules."""
    result = subprocess.run(["sudo", "-n", "systemctl", action, unit])
    if result.returncode:
        raise SystemExit(f"Could not {action} {unit}; run: sudo systemctl {action} {unit}")


def is_project_agent(pid):
    """A stale pidfile must not match or terminate an unrelated process."""
    result = subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    command = result.stdout.strip()
    return result.returncode == 0 and ("clearml_agent daemon --queue cpu" in command or
                                       str(ROOT / "scripts/agent.py") + " --foreground" in command)
