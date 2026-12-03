"""Create local secrets once. Never prints credential values.

Empty secret keys of the template are generated on first run. CLEARML_UI_PASSWORD and
DEMO_PASSWORD may instead come from the environment (e.g. chosen in the Vultr startup
script). --set KEY=VALUE updates non-secret settings such as PUBLIC_HOST on every run.
"""
import argparse
import json
import os
import re
import secrets
from pathlib import Path

GENERATED = {"CLEARML_API_ACCESS_KEY": 32, "CLEARML_API_SECRET_KEY": 32,
             "CLEARML_UI_PASSWORD": 12, "DEMO_PASSWORD": 12}
OVERRIDABLE = ("CLEARML_UI_PASSWORD", "DEMO_PASSWORD")
# Also safe for Compose interpolation and shell quoting.
VALUE = re.compile(r"[A-Za-z0-9._-]+")
KEY = re.compile(r"[A-Z_][A-Z0-9_]*")


def read_env(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines()
                if line and not line.startswith("#") and "=" in line)


def set_values(path, updates):
    lines = path.read_text().splitlines()
    for key, value in updates.items():
        matches = [index for index, line in enumerate(lines) if line.startswith(key + "=")]
        if matches:
            lines[matches[0]] = f"{key}={value}"
        else:
            lines.append(f"{key}={value}")
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o600)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", default=".env.example")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--secrets-dir", default="infra/secrets")
    parser.add_argument("--require-profile")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    path = root / args.env_file
    template = root / args.template
    updates = {}
    for item in args.set:
        key, _, value = item.partition("=")
        if not KEY.fullmatch(key) or (value and not re.fullmatch(r"[A-Za-z0-9._:/@-]+", value)):
            raise SystemExit(f"Invalid --set {key}=...; use KEY=VALUE without spaces or quotes")
        updates[key] = value
    if args.require_profile and path.exists():
        if read_env(path).get("MLOPS_PROFILE") != args.require_profile:
            raise SystemExit("Existing .env belongs to a different profile; use a fresh checkout. No secrets were changed.")
    if not path.exists():
        content = template.read_text()
        for name, size in GENERATED.items():
            value = os.environ.get(name, "") if name in OVERRIDABLE else ""
            if value and (len(value) < 8 or not VALUE.fullmatch(value)):
                raise SystemExit(f"{name} must be at least 8 characters of A-Z a-z 0-9 . _ -")
            content = content.replace(name + "=\n", name + "=" + (value or secrets.token_urlsafe(size)) + "\n")
        path.write_text(content)
        path.chmod(0o600)
    if updates:
        set_values(path, updates)
    env = read_env(path)
    folder = root / args.secrets_dir
    folder.mkdir(exist_ok=True, parents=True)
    config = {"auth": {"fixed_users": {"enabled": True, "pass_hashed": False,
              "users": [{"username": env["CLEARML_UI_USER"], "password": env["CLEARML_UI_PASSWORD"], "name": "Student"}]}}}
    (folder / "apiserver.conf").write_text(json.dumps(config))
    (folder / "apiserver.conf").chmod(0o600)
    print("Local .env and server login configured. Credential values stay in .env.")


if __name__ == "__main__":
    main()
