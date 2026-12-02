"""Create local secrets once. Never prints credential values."""
import json
import secrets
import argparse
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--template", default=".env.example")
parser.add_argument("--env-file", default=".env")
parser.add_argument("--secrets-dir", default="infra/secrets")
parser.add_argument("--require-profile")
args = parser.parse_args()
path = root / args.env_file
template = root / args.template
if args.require_profile and path.exists():
    existing = dict(line.split("=", 1) for line in path.read_text().splitlines() if line and not line.startswith("#"))
    if existing.get("MLOPS_PROFILE") != args.require_profile:
        raise SystemExit("Existing .env belongs to a different profile; use a fresh checkout. No secrets were changed.")
if not path.exists():
    content = template.read_text()
    for name in ("CLEARML_API_ACCESS_KEY", "CLEARML_API_SECRET_KEY", "CLEARML_UI_PASSWORD"):
        content = content.replace(name + "=\n", name + "=" + secrets.token_urlsafe(32) + "\n")
    path.write_text(content)
    path.chmod(0o600)
env = dict(line.split("=", 1) for line in path.read_text().splitlines() if line and not line.startswith("#"))
folder = root / args.secrets_dir
folder.mkdir(exist_ok=True, parents=True)
config = {"auth": {"fixed_users": {"enabled": True, "pass_hashed": False,
          "users": [{"username": env["CLEARML_UI_USER"], "password": env["CLEARML_UI_PASSWORD"], "name": "Student"}]}}}
(folder / "apiserver.conf").write_text(json.dumps(config))
(folder / "apiserver.conf").chmod(0o600)
print("Local .env and server login configured. Credential values stay in .env.")
