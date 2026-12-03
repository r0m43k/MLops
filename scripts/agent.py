import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amazon_ml.common import ROOT, setup, is_project_agent, agent_unit, agent_unit_active, agent_unit_control

setup()
# A preinstalled, pinned local venv is used on Mac. Agent still pulls the queue,
# checks out the exact commit and executes each task. No code is published.
os.environ["CLEARML_AGENT_SKIP_PYTHON_ENV_INSTALL"] = "1"
os.environ["CLEARML_AGENT_SKIP_PIP_VENV_INSTALL"] = str(ROOT / ".venv/bin/python")
os.environ["CLEARML_AGENT_GIT_ALLOW_UNSAFE"] = "1"
if "--foreground" in sys.argv:
    os.execv(sys.executable, [sys.executable, "-m", "clearml_agent", "daemon", "--queue", "cpu",
                              "--create-queue", "--cpu-only", "--foreground"])
unit = agent_unit()
if unit:
    # Server profile: systemd keeps the Agent running across reboots and crashes.
    if agent_unit_active(unit):
        print("Agent already running as systemd unit", unit)
    else:
        agent_unit_control("start", unit)
        print("Agent started as systemd unit", unit, "- logs: journalctl -u", unit)
    sys.exit(0)
pidfile = ROOT / "evidence/agent.pid"
if pidfile.exists():
    try:
        if is_project_agent(int(pidfile.read_text())):
            print("Agent already running", pidfile.read_text())
            sys.exit(0)
    except (OSError, ValueError):
        pass
with (ROOT / "evidence/agent.log").open("a") as log:
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--foreground"],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
pidfile.write_text(str(process.pid))
print("Agent launched, PID", process.pid, "log: evidence/agent.log")
