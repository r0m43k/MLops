"""Create local secrets once. Never prints credential values."""
import json
import secrets
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / ".env"
if not path.exists():
    content = (root / ".env.example").read_text()
    for name in ("CLEARML_API_ACCESS_KEY", "CLEARML_API_SECRET_KEY", "CLEARML_UI_PASSWORD"):
        content = content.replace(name + "=\n", name + "=" + secrets.token_urlsafe(32) + "\n")
    path.write_text(content)
    path.chmod(0o600)
env = dict(line.split("=", 1) for line in path.read_text().splitlines() if line and not line.startswith("#"))
folder = root / "infra/secrets"
folder.mkdir(exist_ok=True)
config = {"auth": {"fixed_users": {"enabled": True, "pass_hashed": False,
          "users": [{"username": env["CLEARML_UI_USER"], "password": env["CLEARML_UI_PASSWORD"], "name": "Student"}]}}}
(folder / "apiserver.conf").write_text(json.dumps(config))
(folder / "apiserver.conf").chmod(0o600)
print("Local .env and server login configured. Credential values stay in .env.")
