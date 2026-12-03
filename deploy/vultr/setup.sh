#!/usr/bin/env bash
# MLOps Amazon Reviews: one-shot installer for a fresh Vultr Cloud Compute server.
#   Plan:  vc2-1c-2gb ($10/month) - 1 vCPU, 2 GB RAM, 55 GB SSD
#   Image: Ubuntu 24.04 LTS x64
#
# Run as root over SSH:
#   curl -fsSL https://raw.githubusercontent.com/r0m43k/MLops/main/deploy/vultr/setup.sh | bash
# or paste the whole file into Vultr "Startup Script" / "Cloud-Init User-Data" (runs at first boot).
#
# Takes about 15-20 minutes (14 on the real vc2-1c-2gb). Progress without login: http://<server-ip>/status
# Full log: /var/log/mlops-setup.log. Re-running is safe: finished steps are skipped and a
# failed step is retried. Logins are printed at the end and saved to /root/mlops-access.txt.
set -Eeuo pipefail

# The whole script is one function: with `curl ... | bash`, bash reads every line before
# running anything, so no child process can consume the rest of the script from stdin.
main() {
# ---------- settings: edit here (startup script) or pass as environment variables ----------
REPO_URL="${REPO_URL:-https://github.com/r0m43k/MLops.git}"
REPO_REF="${REPO_REF:-main}"
APP_USER="${APP_USER:-mlops}"
# Empty = generate. Allowed characters: A-Z a-z 0-9 . _ - (at least 8).
CLEARML_UI_PASSWORD="${CLEARML_UI_PASSWORD:-}"
DEMO_PASSWORD="${DEMO_PASSWORD:-}"
# Empty = the server's public IPv4 address.
PUBLIC_HOST="${PUBLIC_HOST:-}"
SWAP_GB="${SWAP_GB:-4}"
# 1 = rehearsal inside a privileged container: no systemd, swap, zram or sysctl changes.
MLOPS_EMULATED="${MLOPS_EMULATED:-0}"
# --------------------------------------------------------------------------------------------

APP_DIR="/home/${APP_USER}/MLops"
STATE_DIR=/var/lib/mlops-setup
LOG=/var/log/mlops-setup.log
AGENT_UNIT=mlops-agent.service
STACK_UNIT=mlops-stack.service
MAKE_VULTR="make -f Makefile.vultr10"
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
APT="apt-get -o DPkg::Lock::Timeout=900 -y -q"

[ "$(id -u)" -eq 0 ] || { echo "Run as root (sudo bash $0)"; exit 1; }
mkdir -p "$STATE_DIR"
touch "$LOG" && chmod 600 "$LOG"
exec > >(tee -a "$LOG") 2>&1
exec 9>"$STATE_DIR/lock"
flock -n 9 || { echo "Another setup.sh run is in progress (see $LOG)"; exit 1; }

STEPS=(packages memory docker user bootstrap public data images server agent ingest pipeline serving app release checks autostart)
declare -gA TITLES=(
  [packages]="Системные пакеты"
  [memory]="zram, swap и параметры ядра"
  [docker]="Docker Engine"
  [user]="Пользователь ${APP_USER} и код проекта"
  [bootstrap]="Секреты и Python-окружение"
  [public]="Публичный вход Caddy и страница статуса"
  [data]="Исходные данные Amazon Reviews"
  [images]="Docker-образы (компактный Triton вместо 17,5 ГБ)"
  [server]="ClearML Server"
  [agent]="ClearML Agent (systemd, очередь cpu)"
  [ingest]="Датасет: версии 1.0 и 2.0 в ClearML"
  [pipeline]="Пайплайн на агенте: подготовка, обучение blue/green, сравнение"
  [serving]="ClearML Serving + Triton: регистрация моделей"
  [app]="Streamlit, API, Prometheus, Alertmanager, Grafana"
  [release]="Выпуск green и отчёт в ClearML Reports"
  [checks]="Нагрузка, качество, алерт и итоговая проверка"
  [autostart]="Автозапуск после перезагрузки"
)

# ---------------------------------------------------------------- status page helper
cat > "$STATE_DIR/status.py" <<'PY'
"""Maintain the deployment status JSON shown at http://<server>/status (no secrets)."""
import datetime, json, os, shutil, sys, time
path, step_id, state, mirror, owner = sys.argv[1:6]
steps = json.loads(sys.argv[6])
now = time.time()
data = json.load(open(path)) if os.path.exists(path) else {"started": now, "steps": {}}
record = data["steps"].setdefault(step_id, {})
if state == "running":
    record.update(state="running", started=now, finished=None)
elif step_id != "-" and (record.get("state") != state or not record.get("finished")):
    # Re-marking a step finished in an earlier run keeps its original duration.
    record.update(state=state, finished=now)
data["updated"] = now
ordered, current = [], None
for n, (sid, title) in enumerate(steps, 1):
    item = data["steps"].get(sid, {})
    seconds = (item.get("finished") or now) - item["started"] if item.get("started") else None
    ordered.append({"n": n, "id": sid, "title": title, "state": item.get("state", "pending"), "seconds": seconds})
    if item.get("state") in ("running", "failed") and current is None:
        current = ordered[-1]
overall = "failed" if any(s["state"] == "failed" for s in ordered) else \
          "done" if all(s["state"] in ("done", "skipped") for s in ordered) else "running"
current = current or next((s for s in ordered if s["state"] == "pending"), ordered[-1])
iso = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()
public = {"state": overall, "step": current["n"], "total": len(ordered), "title": current["title"],
          "started_at": iso(data["started"]), "updated_at": iso(now),
          "elapsed_seconds": now - data["started"], "steps": ordered}
json.dump(data, open(path, "w"))
if os.path.isdir(os.path.dirname(mirror)):
    with open(mirror + ".tmp", "w") as stream:
        json.dump(public, stream, ensure_ascii=False, indent=1)
    shutil.chown(mirror + ".tmp", owner, owner)
    os.chmod(mirror + ".tmp", 0o644)
    os.replace(mirror + ".tmp", mirror)
PY

steps_json() {
  local sid out="["
  for sid in "${STEPS[@]}"; do out+="[\"$sid\",\"${TITLES[$sid]}\"],"; done
  echo "${out%,}]"
}
status() {  # status <step-id|-> <running|done|skipped|failed>
  local owner="$APP_USER"; id -u "$APP_USER" >/dev/null 2>&1 || owner=root
  python3 "$STATE_DIR/status.py" "$STATE_DIR/status.json" "$1" "$2" \
    "$APP_DIR/evidence/deploy-status.json" "$owner" "$(steps_json)" || true
}

CURRENT=-
on_error() {
  local code=$?
  echo "!!! Step '${CURRENT}' failed (exit ${code}). Fix the cause and run the same setup command again:"
  echo "!!! finished steps are skipped, this one is retried. Log: $LOG"
  [ "$CURRENT" != "-" ] && status "$CURRENT" failed
  exit "$code"
}
trap on_error ERR

as_app() {  # run a shell command as the project user inside the checkout
  # 9>&-: long-lived children (Agent, daemons) must not inherit the setup lock.
  sudo -u "$APP_USER" -H bash -c "cd '$APP_DIR' && $*" 9>&-
}

ensure_dockerd() {  # rehearsal containers have no systemd to start dockerd
  if [ "$MLOPS_EMULATED" = 1 ] && command -v dockerd >/dev/null 2>&1 && ! docker info >/dev/null 2>&1; then
    (dockerd >/var/log/dockerd.log 2>&1 9>&- &)
    for _ in $(seq 60); do docker info >/dev/null 2>&1 && break; sleep 2; done
  fi
}

# ---------------------------------------------------------------- steps
step_packages() {
  $APT update
  # gcc + headers: fallback for any dependency published without a wheel for this platform.
  $APT install ca-certificates curl git make python3 python3-venv python3-dev gcc sudo iproute2 util-linux
}

step_memory() {
  # zram = compressed swap in RAM (fast), checked first; a disk swapfile catches overflow.
  # Best effort: without zram the stack still runs on the disk swapfile, only slower.
  local zram=0
  if modprobe zram 2>/dev/null || { $APT install "linux-modules-extra-$(uname -r)" && modprobe zram; }; then
    if $APT install zram-tools; then
      printf 'ALGO=zstd\nPERCENT=50\nPRIORITY=100\n' > /etc/default/zramswap
      systemctl enable zramswap.service || true
      systemctl restart zramswap.service || echo "WARNING: zramswap.service did not start"
    fi
  else
    echo "WARNING: zram kernel module unavailable, disk swap only"
  fi
  grep -q '^/dev/zram' /proc/swaps && zram=1
  # Vultr images may already ship a disk swapfile; a second one would only take disk space.
  local disk_swap_mib
  disk_swap_mib=$(awk 'NR > 1 && $1 !~ /zram/ && $1 != "/swapfile-mlops" {s += $3} END {print int(s / 1024)}' /proc/swaps)
  if [ "$disk_swap_mib" -ge $((SWAP_GB * 1024 * 9 / 10)) ]; then
    echo "Existing disk swap ${disk_swap_mib} MiB is enough, no extra swapfile"
  elif ! swapon --show=NAME --noheadings | grep -qx /swapfile-mlops; then
    [ -f /swapfile-mlops ] || { fallocate -l "${SWAP_GB}G" /swapfile-mlops || dd if=/dev/zero of=/swapfile-mlops bs=1M count=$((SWAP_GB * 1024)); }
    chmod 600 /swapfile-mlops
    mkswap /swapfile-mlops >/dev/null
    swapon --priority 10 /swapfile-mlops
  fi
  if [ -f /swapfile-mlops ] && ! grep -q '^/swapfile-mlops ' /etc/fstab; then
    echo '/swapfile-mlops none swap sw,pri=10 0 0' >> /etc/fstab
  fi
  {
    echo "vm.max_map_count = 262144"            # Elasticsearch
    if [ "$zram" = 1 ]; then
      echo "vm.swappiness = 100"                # prefer compressing idle pages over dropping cache
      echo "vm.page-cluster = 0"                # no swap read-ahead for zram
    else
      echo "vm.swappiness = 60"
    fi
  } > /etc/sysctl.d/99-mlops.conf
  sysctl --system >/dev/null
  swapon --show
}

step_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    install -m 0755 -d /etc/apt/keyrings /etc/docker
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    chmod a+r /etc/apt/keyrings/docker.asc
    # shellcheck disable=SC1091
    . /etc/os-release
    cat > /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${UBUNTU_CODENAME:-$VERSION_CODENAME}
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
    # Classic overlay2 store: no second, compressed copy of every image on a 55 GB disk.
    [ -f /etc/docker/daemon.json ] || cat > /etc/docker/daemon.json <<'EOF'
{
  "log-driver": "json-file",
  "log-opts": {"max-size": "5m", "max-file": "2"},
  "features": {"containerd-snapshotter": false},
  "live-restore": true
}
EOF
    $APT update
    $APT install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  fi
  if [ "$MLOPS_EMULATED" = 1 ]; then
    ensure_dockerd
  else
    systemctl enable --now docker.service
  fi
  docker version --format 'Docker {{.Server.Version}}'
  docker compose version
  if command -v ufw >/dev/null 2>&1 && ufw status | grep -q "Status: active"; then
    ufw allow 22/tcp && ufw allow 80/tcp && ufw allow 8080/tcp
  fi
}

step_user() {
  id -u "$APP_USER" >/dev/null 2>&1 || useradd --create-home --shell /bin/bash "$APP_USER"
  usermod -aG docker "$APP_USER"
  if [ -s /root/.ssh/authorized_keys ] && [ ! -e "/home/$APP_USER/.ssh/authorized_keys" ]; then
    install -d -m 700 -o "$APP_USER" -g "$APP_USER" "/home/$APP_USER/.ssh"
    install -m 600 -o "$APP_USER" -g "$APP_USER" /root/.ssh/authorized_keys "/home/$APP_USER/.ssh/authorized_keys"
  fi
  if [ "$MLOPS_EMULATED" = 1 ]; then
    sudo -u "$APP_USER" -H git config --global --add safe.directory '*'
  fi
  if [ ! -d "$APP_DIR/.git" ]; then
    sudo -u "$APP_USER" -H git clone --branch "$REPO_REF" "$REPO_URL" "$APP_DIR"
  else
    sudo -u "$APP_USER" -H git -C "$APP_DIR" fetch --quiet origin "$REPO_REF"
    sudo -u "$APP_USER" -H git -C "$APP_DIR" checkout --quiet "$REPO_REF"
    sudo -u "$APP_USER" -H git -C "$APP_DIR" merge --ff-only --quiet "origin/$REPO_REF"
  fi
  sudo -u "$APP_USER" -H mkdir -p "$APP_DIR/evidence"
  sudo -u "$APP_USER" -H git -C "$APP_DIR" log --oneline -1
  if [ "$MLOPS_EMULATED" != 1 ]; then
    for unit in "$AGENT_UNIT" "$STACK_UNIT"; do
      sed -e "s#@APP_DIR@#$APP_DIR#g" -e "s#@APP_USER@#$APP_USER#g" \
        "$APP_DIR/deploy/vultr/$unit" > "/etc/systemd/system/$unit"
    done
    systemctl daemon-reload
    # The project user may start/stop only its Agent unit (make agent / make stop).
    cat > /etc/sudoers.d/mlops-agent <<EOF
$APP_USER ALL=(root) NOPASSWD: /usr/bin/systemctl start $AGENT_UNIT, /usr/bin/systemctl stop $AGENT_UNIT, /usr/bin/systemctl restart $AGENT_UNIT
EOF
    chmod 440 /etc/sudoers.d/mlops-agent
    visudo -cf /etc/sudoers.d/mlops-agent
  fi
}

detect_public_host() {
  [ -n "$PUBLIC_HOST" ] && return
  # Vultr metadata service first, then the source address of the default route.
  PUBLIC_HOST="$(curl -fsS --max-time 3 http://169.254.169.254/v1/interfaces/0/ipv4/address 2>/dev/null || true)"
  if ! [[ "$PUBLIC_HOST" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    PUBLIC_HOST="$(ip -4 route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") {print $(i + 1); exit}}')"
  fi
}

step_bootstrap() {
  detect_public_host
  local unit_setting="MLOPS_AGENT_UNIT=$AGENT_UNIT"
  [ "$MLOPS_EMULATED" = 1 ] && unit_setting="MLOPS_AGENT_UNIT="
  # Chosen passwords reach bootstrap through a private file, not a command line.
  local secrets="$STATE_DIR/bootstrap.env"
  (umask 077; : > "$secrets")
  [ -n "$CLEARML_UI_PASSWORD" ] && echo "CLEARML_UI_PASSWORD=$CLEARML_UI_PASSWORD" >> "$secrets"
  [ -n "$DEMO_PASSWORD" ] && echo "DEMO_PASSWORD=$DEMO_PASSWORD" >> "$secrets"
  chown "$APP_USER" "$secrets"
  # The pinned wheels (numpy 1.26, onnxruntime 1.19, ...) exist for Python 3.12. Newer Ubuntu
  # releases ship a newer python3, so the project venv then uses a standalone CPython 3.12 from uv.
  local venv_python=python3
  if ! python3 -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'; then
    as_app "test -x ~/.local/bin/uv || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh"
    as_app "~/.local/bin/uv python install 3.12"
    venv_python="$(as_app "~/.local/bin/uv python find 3.12")"
    echo "Project venv interpreter: $venv_python"
  fi
  as_app "set -a; . '$secrets'; set +a; $MAKE_VULTR bootstrap VENV_PYTHON='$venv_python' BOOTSTRAP_SET='PUBLIC_HOST=$PUBLIC_HOST $unit_setting'"
  rm -f "$secrets"
}

step_public()   { as_app "$MAKE_VULTR public-up"; }
step_data()     { as_app "$MAKE_VULTR fetch"; }
step_images()   { as_app "$MAKE_VULTR images"; df -h /; }
step_server()   { as_app "$MAKE_VULTR server-up"; }
step_agent() {
  if [ "$MLOPS_EMULATED" = 1 ]; then
    as_app "$MAKE_VULTR agent"
  else
    systemctl enable --now "$AGENT_UNIT"
    systemctl is-active "$AGENT_UNIT"
  fi
}
step_ingest()   { as_app "$MAKE_VULTR ingest"; }
step_pipeline() { as_app "$MAKE_VULTR pipeline"; }
step_serving()  { as_app "$MAKE_VULTR serving-init serving-register serving-up"; }
step_app()      { as_app "$MAKE_VULTR app-up"; }
step_release()  { as_app "$MAKE_VULTR release VERSION=green && $MAKE_VULTR report"; }
step_checks()   { as_app "$MAKE_VULTR load quality alert-demo wait-alerts verify vultr10-probe"; }
step_autostart() {
  [ "$MLOPS_EMULATED" = 1 ] && return 0
  systemctl enable "$STACK_UNIT"
}

skip_in_emulation() { [ "$MLOPS_EMULATED" = 1 ] && [[ " memory autostart " == *" $1 "* ]]; }

free_crashkernel() {
  # Ubuntu reserves RAM for kernel crash dumps (kdump): crashkernel=2G-4G:320M takes 320 MB,
  # 16% of a 2 GB server. Drop the reservation once and reboot; the next run continues.
  [ "$MLOPS_EMULATED" = 1 ] && return 0
  grep -q 'crashkernel=' /proc/cmdline || return 0
  if [ -f "$STATE_DIR/crashkernel-off" ]; then
    echo "WARNING: $(grep -o 'crashkernel=[^ ]*' /proc/cmdline) is still active after a reboot; continuing with less RAM"
    return 0
  fi
  if ! command -v update-grub >/dev/null 2>&1; then
    echo "WARNING: no update-grub, cannot drop $(grep -o 'crashkernel=[^ ]*' /proc/cmdline)"
    return 0
  fi
  echo "Freeing RAM reserved for kernel crash dumps: $(grep -o 'crashkernel=[^ ]*' /proc/cmdline)"
  if [ -f /etc/default/kdump-tools ]; then
    sed -i 's/^USE_KDUMP=.*/USE_KDUMP=0/' /etc/default/kdump-tools
  fi
  local f
  for f in /etc/default/grub /etc/default/grub.d/*.cfg; do
    if [ -f "$f" ]; then sed -i -E "s/ ?crashkernel=[^\"' ]*//g" "$f"; fi
  done
  update-grub
  touch "$STATE_DIR/crashkernel-off"
  echo "=================================================================="
  echo "The server reboots in 10 seconds to free this memory."
  echo "In about a minute connect again and run the same setup command: it continues from here."
  echo "=================================================================="
  sleep 10
  systemctl reboot
  exit 0
}

# ---------------------------------------------------------------- preflight
. /etc/os-release
echo "=== MLOps Amazon setup $(date -u +%FT%TZ) on ${PRETTY_NAME}, $(uname -m), $(nproc) vCPU"
[ "$(uname -m)" = x86_64 ] || [ "$MLOPS_EMULATED" = 1 ] || { echo "x86_64 server required"; exit 1; }
if [ "${ID:-}" != ubuntu ] || dpkg --compare-versions "${VERSION_ID:-0}" lt 24.04; then
  echo "Ubuntu 24.04 LTS x64 or newer required, found ${PRETTY_NAME:-unknown}."
  echo "Vultr: open the server -> Settings -> Change OS -> Ubuntu 24.04 LTS x64, then run this again."
  [ "${MLOPS_ANY_OS:-0}" = 1 ] || exit 1
  echo "WARNING: continuing on an untested OS because MLOPS_ANY_OS=1"
elif [ "$VERSION_ID" != 24.04 ]; then
  echo "NOTE: rehearsed on Ubuntu 24.04; on ${VERSION_ID} the project venv gets Python 3.12 from uv"
fi
free_crashkernel
mem_mib=$(awk '/MemTotal/ {print int($2 / 1024)}' /proc/meminfo)
disk_gib=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
echo "RAM ${mem_mib} MiB, free disk ${disk_gib} GiB"
[ "$mem_mib" -ge 1500 ] || { echo "At least 2 GB RAM required (found ${mem_mib} MiB)"; exit 1; }
[ "$mem_mib" -ge 1800 ] || echo "WARNING: only ${mem_mib} MiB RAM visible; the stack relies more on swap"
if [ ! -f "$STATE_DIR/images.done" ] && [ "$disk_gib" -lt 35 ]; then
  echo "At least 35 GB of free disk required for the first image build"; exit 1
fi

ensure_dockerd
for sid in "${STEPS[@]}"; do
  if [ -f "$STATE_DIR/$sid.done" ]; then
    echo "--- [skip] ${TITLES[$sid]} (done earlier)"
    status "$sid" "done"
    continue
  fi
  if skip_in_emulation "$sid"; then
    status "$sid" skipped
    continue
  fi
  CURRENT="$sid"
  echo
  echo "=== [$(date -u +%H:%M:%S)] ${TITLES[$sid]}"
  status "$sid" running
  started=$SECONDS
  "step_$sid"
  touch "$STATE_DIR/$sid.done"
  status "$sid" "done"
  echo "--- done in $((SECONDS - started)) s"
done
CURRENT=-

# ---------------------------------------------------------------- summary
envget() { sed -n "s/^$1=//p" "$APP_DIR/.env" | head -1; }
HOST="$(envget PUBLIC_HOST)"
summary="MLOps Amazon Reviews on ${HOST}

Landing page, Streamlit, API, Grafana, Prometheus, Alertmanager:
  http://${HOST}/
  login: $(envget DEMO_USER)   password: $(envget DEMO_PASSWORD)

ClearML Web UI (datasets, pipeline, experiments, models, reports, serving):
  http://${HOST}:8080/
  login: $(envget CLEARML_UI_USER)   password: $(envget CLEARML_UI_PASSWORD)

Deployment status (no login): http://${HOST}/status
SSH: ssh ${APP_USER}@${HOST}, then: cd ~/MLops && make -f Makefile.vultr10 status"
(umask 077; echo "$summary" > /root/mlops-access.txt)
echo
echo "=================================================================="
echo "$summary"
echo "=================================================================="
echo "Saved to /root/mlops-access.txt"
}

main "$@" </dev/null
