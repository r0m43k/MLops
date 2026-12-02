import json
import subprocess
import sys
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile", ["budget", "vultr10"])
def test_budget_creates_private_credentials_in_fresh_environment(tmp_path, profile):
    envfile = tmp_path / ".env"
    config = tmp_path / "secrets"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/bootstrap.py"),
                             "--template", f".env.{profile}.example", "--env-file", str(envfile),
                             "--secrets-dir", str(config), "--require-profile", profile],
                            cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    values = dict(line.split("=", 1) for line in envfile.read_text().splitlines() if line and not line.startswith("#"))
    assert values["MLOPS_PROFILE"] == profile
    assert values["CLEARML_API_SECRET_KEY"] and values["CLEARML_UI_PASSWORD"]
    assert values["CLEARML_API_SECRET_KEY"] not in result.stdout
    assert envfile.stat().st_mode & 0o777 == 0o600
    actual = json.loads((config / "apiserver.conf").read_text())
    assert actual["auth"]["fixed_users"]["users"][0]["password"] == values["CLEARML_UI_PASSWORD"]


@pytest.mark.parametrize("profile", ["budget", "vultr10"])
def test_budget_refuses_to_overwrite_mac_environment(tmp_path, profile):
    envfile = tmp_path / ".env"
    original = "CLEARML_WORKER_ID=mac-cpu-worker\nCLEARML_API_SECRET_KEY=keep-this-local\n"
    envfile.write_text(original)
    config = tmp_path / "secrets"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/bootstrap.py"),
                             "--template", f".env.{profile}.example", "--env-file", str(envfile),
                             "--secrets-dir", str(config), "--require-profile", profile],
                            cwd=ROOT, text=True, capture_output=True)
    assert result.returncode != 0
    assert envfile.read_text() == original
    assert not config.exists()
