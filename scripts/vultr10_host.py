"""Prepare swap and Elasticsearch mapping on the dedicated Ubuntu demo VPS."""
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
    raise SystemExit("Run only on the dedicated Linux x86_64 VPS; no changes made")
if os.geteuid() != 0:
    raise SystemExit("Run: sudo python3 scripts/vultr10_host.py")

swap = Path("/swapfile-mlops")
size = 4 * 1024**3
active = {line.split()[0] for line in Path("/proc/swaps").read_text().splitlines()[1:]}
if not swap.exists():
    if shutil.disk_usage("/").free < size + 32 * 1024**3:
        raise SystemExit("Need 36 GiB free before adding 4 GiB swap and pulling images")
    # Publish only after successful formatting; interruption cannot leave an
    # unformatted final file. link() refuses to replace a concurrently made file.
    with tempfile.NamedTemporaryFile(dir="/", prefix=".mlops-swap-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            os.fchmod(stream.fileno(), 0o600)
            os.posix_fallocate(stream.fileno(), 0, size)
            subprocess.run(["mkswap", str(pending)], check=True)
            os.link(pending, swap)
        finally:
            pending.unlink(missing_ok=True)
elif swap.stat().st_size != size or swap.is_symlink():
    raise SystemExit("Existing /swapfile-mlops is not our expected 4 GiB regular file; no overwrite")
if str(swap) not in active:
    subprocess.run(["swapon", str(swap)], check=True)
fstab = Path("/etc/fstab")
content = fstab.read_text()
if not any(line.split() and line.split()[0] == str(swap) for line in content.splitlines() if not line.lstrip().startswith("#")):
    with fstab.open("a") as stream:
        stream.write("\n/swapfile-mlops none swap sw 0 0\n")
settings = "vm.max_map_count=524288\nvm.swappiness=60\n"
Path("/etc/sysctl.d/99-mlops-vultr10.conf").write_text(settings)
subprocess.run(["sysctl", "-p", "/etc/sysctl.d/99-mlops-vultr10.conf"], check=True)
print("Configured 4 GiB swap and Elasticsearch settings. No paid resources created.")
