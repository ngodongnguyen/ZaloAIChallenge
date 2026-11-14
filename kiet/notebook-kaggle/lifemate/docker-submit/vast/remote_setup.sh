#!/bin/bash
# Chạy trên VM Vast (root), do vast_up.sh gọi; chạy lại bao nhiêu lần cũng được.
# Cài driver NVIDIA >= 595 (base CUDA 13.2), pigz/rsync, nvidia-container-toolkit; tắt unattended-upgrades.
# Dòng cuối: SETUP_OK (xong) | SETUP_REBOOT (vừa cài driver, cần reboot rồi chạy lại) | SETUP_FAIL <lý do>.
set -u
WANT_DRIVER=${WANT_DRIVER:-595}
export DEBIAN_FRONTEND=noninteractive
APT="apt-get -y -q -o DPkg::Lock::Timeout=-1"
fail() { echo "SETUP_FAIL $*"; exit 1; }

[ "$(cat /proc/1/comm)" = systemd ] || fail "không phải VM (PID 1 = $(cat /proc/1/comm))"
command -v docker >/dev/null || fail "không có docker"
mkdir -p /work/logs

systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1

cur=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
installed=$(dpkg-query -W -f='${Status}' "nvidia-driver-$WANT_DRIVER" 2>/dev/null | grep -c "ok installed")
echo "driver đang chạy: ${cur:-none}, nvidia-driver-$WANT_DRIVER đã cài: $installed"

need=""
command -v pigz >/dev/null || need="$need pigz"
command -v rsync >/dev/null || need="$need rsync"
reboot_needed=0
if [ "${cur%%.*}" -lt "$WANT_DRIVER" ] 2>/dev/null || [ -z "$cur" ]; then
    if [ "$installed" = 1 ]; then
        reboot_needed=1   # đã cài nhưng chưa nạp
    else
        held=$(apt-mark showhold)
        [ -n "$held" ] && apt-mark unhold $held
        need="$need nvidia-driver-$WANT_DRIVER"
    fi
fi

if [ -n "$need" ]; then
    $APT update && $APT install $need || fail "apt install$need"
fi
if dpkg-query -W -f='${Status}' "nvidia-driver-$WANT_DRIVER" 2>/dev/null | grep -q "ok installed"; then
    apt-mark hold "nvidia-driver-$WANT_DRIVER" >/dev/null
fi
case "$need" in *nvidia-driver*) reboot_needed=1;; esac

if ! command -v nvidia-ctk >/dev/null; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    $APT update && $APT install nvidia-container-toolkit || fail "apt install nvidia-container-toolkit"
    nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
fi

if [ "$reboot_needed" = 1 ]; then echo SETUP_REBOOT; exit 0; fi

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
docker run --rm --gpus all nvidia/cuda:13.2.0-base-ubuntu22.04 nvidia-smi -L || fail "docker --gpus không chạy"
echo SETUP_OK
