"""Write the Caddy basic-auth user file from DEMO_USER / DEMO_PASSWORD in .env.

The bcrypt hash is produced by `caddy hash-password` from the same image the stack runs;
the password is passed on stdin, so it never appears in a process list or in output.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "infra/vultr10/compose.yaml"
OUTPUT = ROOT / "infra/caddy-secrets/users.caddy"


def main():
    env = dict(line.split("=", 1) for line in (ROOT / ".env").read_text().splitlines()
               if line and not line.startswith("#") and "=" in line)
    user, password = env.get("DEMO_USER", ""), env.get("DEMO_PASSWORD", "")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", user) or len(password) < 8:
        raise SystemExit("Set DEMO_USER and DEMO_PASSWORD (8+ characters) in .env; run bootstrap first")
    image = re.search(r"^\s*image:\s*(caddy:\S+)\s*$", COMPOSE.read_text(), re.M).group(1)
    result = subprocess.run(["docker", "run", "--rm", "-i", image, "caddy", "hash-password"],
                            input=password + "\n", text=True, capture_output=True, check=True)
    hashed = result.stdout.strip().splitlines()[-1]
    if not hashed.startswith("$2"):
        raise SystemExit("Unexpected output from caddy hash-password")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(f"{user} {hashed}\n")
    OUTPUT.chmod(0o600)
    print(f"Basic auth configured for user {user} (bcrypt hash in {OUTPUT.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
