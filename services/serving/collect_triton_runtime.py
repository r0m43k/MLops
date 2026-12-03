"""Collect a CPU ONNX runtime from the pinned upstream image, unchanged.

Run only in the Docker build's source stage. Native dependencies come from the
same Ubuntu image as Triton/Python; no shared-library or Python package upgrades
are performed. GPU execution providers and unrelated model backends are omitted.
"""
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


target = Path(sys.argv[1])
target.mkdir(parents=True, exist_ok=True)
copied = set()
dangling_links = []


def relative_link(link, location):
    """Absolute link text would escape the target tree during the build."""
    return os.path.relpath(link, str(location.parent.resolve())) if os.path.isabs(link) else link


def next_hop(link):
    """One step of a symlink chain, resolved like the kernel does (from the real parent)."""
    return Path(os.path.normpath(str(link.parent.resolve() / os.readlink(link))))


def copy_link(source):
    output = target / source.relative_to("/")
    if not output.is_symlink() and not output.exists():
        output.symlink_to(relative_link(os.readlink(source), source))


def ensure_parents(source):
    """Recreate parent directories, keeping directory symlinks as symlinks.

    Ubuntu uses merged /usr (/lib -> usr/lib) and CUDA uses /usr/local/cuda ->
    /etc/alternatives/cuda -> /usr/local/cuda-11.x. Relative file links such as
    libc.so.6 -> libc-2.31.so only resolve if every link of those chains exists
    in the result as well. Only links and destination directories are created,
    never the whole tree behind them.
    """
    current = Path("/")
    for part in source.parent.parts[1:]:
        current = current / part
        output = target / current.relative_to("/")
        if current.is_symlink():
            copy_link(current)
            ensure_parents(next_hop(current) / "placeholder")
        elif not output.exists():
            output.mkdir()
            shutil.copystat(current, output)


def collect(source):
    source = Path(source)
    key = str(source)
    if key in copied:
        return
    if not source.exists() and not source.is_symlink():
        raise RuntimeError("Required runtime path is absent: " + key)
    copied.add(key)
    ensure_parents(source)
    output = target / source.relative_to("/")
    if source.is_symlink():
        copy_link(source)
        hop = next_hop(source)
        if hop.exists() or hop.is_symlink():
            collect(hop)
        else:
            # Ubuntu's documentation contains pre-existing dangling links.
            # Preserve them without inventing files or dropping license trees.
            dangling_links.append(key)
    elif source.is_dir():
        output.mkdir(exist_ok=True)
        shutil.copystat(source, output)
        for child in source.iterdir():
            collect(child)
    elif source.is_file():
        shutil.copy2(source, output)
    else:
        raise RuntimeError("Unexpected non-file runtime path: " + key)


roots = [
    "/usr/bin/python3", "/usr/lib/python3.8", "/usr/lib/python3/dist-packages",
    "/usr/local/lib/python3.8/dist-packages", "/root/clearml",
    "/bin/bash", "/bin/dash", "/usr/bin/env", "/usr/bin/curl",
    "/bin/cat", "/bin/ls", "/bin/uname", "/bin/ps",
    "/opt/tritonserver/bin/tritonserver", "/opt/tritonserver/lib",
    "/opt/tritonserver/LICENSE", "/opt/tritonserver/TRITON_VERSION",
    "/opt/tritonserver/NVIDIA_Deep_Learning_Container_License.pdf",
    "/opt/tritonserver/third-party-src", "/usr/share/doc",
    "/etc/ssl/certs", "/etc/ssl/openssl.cnf", "/usr/share/ca-certificates",
    "/usr/share/zoneinfo", "/etc/nsswitch.conf", "/etc/passwd", "/etc/group",
    "/etc/os-release",
    "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d",
]
backend = Path("/opt/tritonserver/backends/onnxruntime")
roots += [str(backend / name) for name in (
    "libtriton_onnxruntime.so", "libonnxruntime.so", "libonnxruntime_providers_shared.so",
)]
roots += glob.glob(str(backend / "LICENSE*"))
for pattern in ("/lib/x86_64-linux-gnu/libnss_files.so*", "/lib/x86_64-linux-gnu/libnss_dns.so*",
                "/usr/lib/ssl/cert.pem", "/usr/lib/ssl/openssl.cnf", "/etc/protocols", "/etc/services"):
    roots += glob.glob(pattern)
for source in roots:
    collect(source)

# Source /bin/sh is an NVIDIA wrapper; ordinary POSIX shell is sufficient here.
shell = target / "bin/sh"
if not shell.exists() and not shell.is_symlink():
    shell.symlink_to("dash")
for name in ("tmp", "models", "root/.clearml", "opt/mlops"):
    (target / name).mkdir(parents=True, exist_ok=True)
(target / "tmp").chmod(0o1777)

environment = dict(os.environ)
environment["LD_LIBRARY_PATH"] = ":".join([
    "/opt/tritonserver/lib", str(backend), "/usr/local/cuda/targets/x86_64-linux/lib",
    environment.get("LD_LIBRARY_PATH", ""),
])
checked = set()
# Optional Python extension modules may already be broken in the source image
# (tritonclient's CUDA shared-memory helper needs libcudart.so.12, which the
# image never shipped). They are never imported on the CPU path; record them
# instead of failing. Triton, its backends and the interpreter stay strict.
OPTIONAL_PREFIXES = ("/usr/local/lib/python3.8/dist-packages/",)
preexisting_unresolved = {}
while True:
    pending = [Path(path) for path in copied if path not in checked and Path(path).is_file()]
    if not pending:
        break
    for source in pending:
        checked.add(str(source))
        with source.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                continue
        result = subprocess.run(["ldd", str(source)], env=environment, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if "not found" in result.stdout:
            missing = sorted(line.split("=>")[0].strip() for line in result.stdout.splitlines()
                             if "not found" in line)
            if not str(source).startswith(OPTIONAL_PREFIXES):
                raise RuntimeError("Unresolved native dependency for {}:\n{}".format(source, result.stdout))
            preexisting_unresolved[str(source)] = missing
        # ldd also reports each binary's loader without the '=>' prefix.
        for line in result.stdout.splitlines():
            match = re.search(r"(?:=>\s*)?(/[^\s]+)", line)
            if match:
                collect(match.group(1))

manifest = {
    "source_image": "allegroai/clearml-serving-triton:1.3.2@sha256:61c03c6e442acce4c704107910ac1ff99552d8352621ca5b8c76e832d3d86752",
    "python": sys.version,
    "purpose": "Same Triton 2.25.0, upstream ClearML helper and Python environment; CPU ONNX backend only",
    "unchanged_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
        "/opt/tritonserver/bin/tritonserver", "/opt/tritonserver/lib/libtritonserver.so",
        str(backend / "libtriton_onnxruntime.so"), str(backend / "libonnxruntime.so"),
        "/root/clearml/clearml_serving/engines/triton/triton_helper.py",
    )},
    "copied_paths": sorted(copied),
    "preexisting_dangling_symlinks": sorted(dangling_links),
    "preexisting_unresolved_optional_modules": preexisting_unresolved,
}
(target / "opt/mlops/compact-runtime-manifest.json").write_text(json.dumps(manifest, indent=2))
print("Collected {} runtime paths without changing binary/package versions".format(len(copied)))
