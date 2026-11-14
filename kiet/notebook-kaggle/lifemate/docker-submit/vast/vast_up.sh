#!/bin/bash
# Thuê + cài máy Vast cho Docker LifeMate bằng 1 lệnh (chạy trên máy local). Không có timeout: mọi vòng chờ tự thoát khi
# xong hoặc khi lỗi (máy exited/offline, job remote chết). Agent chạy lệnh này ở nền rồi chờ báo xong.
#
#   vast_up.sh                       thuê VM RTX 3090 rẻ nhất phù hợp (template VM, mạng lên/xuống >= 500 Mb/s để upload
#                                    image 18.6 GB lên Drive kịp), cài hết
#   vast_up.sh --offer <offer_id>    thuê đúng offer đó
#   vast_up.sh --instance <id>       chỉ cài trên máy đã thuê
#   --disk N (mặc định 150; private test 80) --gpu RTX_3090 --gdrive <file_id> (tải .tar.gz từ Drive + docker load)
#   --no-data (không rsync public test + docker-submit) --label <nhãn>
#
# Xong: driver >= 595, docker --gpus chạy được, /work/{data,data20}/public_test, /work/docker-submit, /work/exp.sh;
# dòng cuối in VAST_UP_OK <id> (lỗi: VAST_UP_FAIL <lý do>). Sau đó `ssh zac-vast` / VS Code Remote-SSH `zac-vast` vào thẳng.
set -u
TEMPLATE=5df39691ff50e9d67c831bbfc40dbcb8   # "Ubuntu 22.04 VM" creator 62897; KHÔNG dùng eb81138672b619694cbce2fda9414035
HERE=$(cd "$(dirname "$0")" && pwd)
SUBMIT=$(dirname "$HERE")
ROOT=$(git -C "$HERE" rev-parse --show-toplevel)
PUBTEST="$ROOT/dataset/lifemate/train+public_test/public_test"
PUBKEY=$(cat "$HOME/.ssh/id_ed25519.pub")

OFFER="" ID="" DISK=150 GPU=RTX_3090 GDRIVE="" DATA=1 LABEL=zac-lifemate
while [ $# -gt 0 ]; do
    case $1 in
        --offer) OFFER=$2; shift;; --instance) ID=$2; shift;; --disk) DISK=$2; shift;; --gpu) GPU=$2; shift;;
        --gdrive) GDRIVE=$2; shift;; --no-data) DATA=0;; --label) LABEL=$2; shift;;
        *) echo "tham số lạ: $1"; exit 2;;
    esac; shift
done

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { log "VAST_UP_FAIL $*"; exit 1; }
status() { vastai show instance "$1" --raw 2>/dev/null | python3 -c 'import json,sys;print(json.load(sys.stdin).get("actual_status"))' 2>/dev/null; }

# Key SSH của máy này phải có trong tài khoản Vast thì máy mới tự nhận.
vastai show ssh-keys --raw | grep -qF "$(echo "$PUBKEY" | cut -d' ' -f2)" \
    || { log "thêm key SSH vào tài khoản Vast"; vastai create ssh-key "$PUBKEY" >/dev/null; }

wait_running() {   # chờ actual_status=running; exited/offline → lỗi
    local s last=""
    while :; do
        s=$(status "$1")
        [ "$s" != "$last" ] && log "instance $1: ${s:-?}" && last=$s
        case "$s" in running) return 0;; exited|offline) return 1;; esac
        sleep 15
    done
}

ssh_cfg() {   # config SSH riêng cho instance này (không đụng cache / known_hosts của zac-vast mà phiên khác đang dùng)
    CFG="$HOME/.cache/vast-up/ssh_config_$1"; mkdir -p "$(dirname "$CFG")"
    cat > "$CFG" <<EOF
Host vast-$1
    ProxyCommand $HOME/.local/bin/vast-ssh-proxy $1 vast-$1
    HostKeyAlias vast-$1
    User root
    IdentityFile $HOME/.ssh/id_ed25519
    StrictHostKeyChecking accept-new
    BatchMode yes
    ConnectTimeout 15
    ServerAliveInterval 30
    ServerAliveCountMax 6
EOF
}
R() { ssh -F "$CFG" "vast-$ID" "$@" 2>/dev/null; }

wait_ssh() {   # chờ SSH vào được; key bị từ chối thì attach lại
    until R true; do
        [ "$(status "$ID")" = running ] || wait_running "$ID" || return 1
        vastai attach ssh "$ID" "$PUBKEY" >/dev/null 2>&1
        sleep 15
    done
}

# Chạy lệnh tách khỏi SSH trên VM, chờ tới khi có file .done hoặc tiến trình chết, rồi in exit code + cuối log.
remote_job() {   # remote_job <tên> <lệnh>
    local j=$1; shift
    printf '%s\n' "$*" | R "mkdir -p /work/logs; cat > /work/logs/$j.sh" || return 1
    R "rm -f /work/logs/$j.done; nohup bash -c 'bash /work/logs/$j.sh; echo EXIT=\$? > /work/logs/$j.done' > /work/logs/$j.log 2>&1 & echo \$! > /work/logs/$j.pid" \
        || return 1
    until R "[ -f /work/logs/$j.done ] || ! kill -0 \$(cat /work/logs/$j.pid) 2>/dev/null"; do sleep 15; done
    R "cat /work/logs/$j.done 2>/dev/null || echo EXIT=died; tail -n 5 /work/logs/$j.log"
}

is_vm() { [ "$(R 'cat /proc/1/comm; command -v docker >/dev/null && echo docker' | tr '\n' ' ')" = "systemd docker " ]; }

rent() {   # rent <offer_id> → đặt ID; máy lên thành container (không phải VM) thì destroy, trả lỗi
    local out
    out=$(vastai create instance "$1" --template_hash "$TEMPLATE" --disk "$DISK" --ssh --direct --label "$LABEL" --raw 2>&1)
    ID=$(echo "$out" | python3 -c 'import json,sys;print(json.load(sys.stdin)["new_contract"])' 2>/dev/null) \
        || { log "thuê offer $1 lỗi: $(echo "$out" | tail -1)"; return 1; }
    log "đã thuê offer $1 → instance $ID"
    ssh_cfg "$ID"
    if wait_running "$ID" && wait_ssh && is_vm; then return 0; fi
    log "instance $ID không lên VM đúng (container / exited) → destroy"
    vastai destroy instance "$ID" -y >/dev/null 2>&1; ID=""; return 1
}

# 1. Thuê máy (hoặc dùng máy có sẵn)
if [ -n "$ID" ]; then
    ssh_cfg "$ID"; wait_running "$ID" || die "instance $ID không chạy"; wait_ssh || die "không SSH được $ID"
    is_vm || die "instance $ID không phải VM có docker (thuê lại bằng template $TEMPLATE)"
else
    if [ -n "$OFFER" ]; then offers=$OFFER
    else
        offers=$(vastai search offers "gpu_name=$GPU num_gpus=1 rentable=true vms_enabled=true disk_space>=$DISK reliability>0.97 inet_down>=500 inet_up>=500 cpu_ram>=60 cpu_cores_effective>=12" \
            -o dph_total --raw | python3 -c '
import json,sys
for o in json.load(sys.stdin)[:3]:
    print(o["id"])
    print("  offer %s $%.3f/h %s %sc ram %.0fG disk_bw %.0fMB/s net %.0f/%.0fMb/s" % (o["id"], o["dph_total"], o.get("cpu_name"),
          o.get("cpu_cores_effective"), o.get("cpu_ram", 0)/1024, o.get("disk_bw") or 0, o.get("inet_down") or 0, o.get("inet_up") or 0), file=sys.stderr)')
        [ -n "$offers" ] || die "không có offer $GPU VM nào"
    fi
    for o in $offers; do rent "$o" && break; done
    [ -n "$ID" ] || die "thử hết offer mà không có VM dùng được"
fi
log "VM ok: instance $ID"

# 2. Cài driver/toolkit (tách trên VM) song song với rsync dữ liệu + code
R "mkdir -p /work/logs" && scp -F "$CFG" -q "$HERE/remote_setup.sh" "$HERE/exp.sh" "vast-$ID:/work/" || die "scp script"
R "chmod +x /work/remote_setup.sh /work/exp.sh"
if [ "$DATA" = 1 ]; then
    (
        rsync -a -e "ssh -F $CFG" "$PUBTEST" "vast-$ID:/work/data/" &&
        R 'rm -rf /work/data20; mkdir -p /work/data20 && cp -al /work/data/public_test /work/data20/ &&
           cd /work/data20/public_test && head -20 public_test.jsonl > t && mv t public_test.jsonl' &&
        rsync -a --exclude __pycache__ -e "ssh -F $CFG" "$SUBMIT/" "vast-$ID:/work/docker-submit/" &&
        echo SYNC_OK
    ) > "$CFG.sync" 2>&1 &
    SYNC_PID=$!
fi
log "cài driver / toolkit trên VM"
res=$(remote_job setup /work/remote_setup.sh); echo "$res"
if echo "$res" | grep -q SETUP_REBOOT; then
    [ "$DATA" = 1 ] && wait "$SYNC_PID"
    boot=$(R 'cat /proc/sys/kernel/random/boot_id')
    log "reboot để nạp driver"
    R '(sleep 2; reboot) >/dev/null 2>&1 &'
    until b=$(R 'cat /proc/sys/kernel/random/boot_id') && [ -n "$b" ] && [ "$b" != "$boot" ]; do
        [ "$(status "$ID")" = running ] || wait_running "$ID" || die "instance $ID dừng khi reboot"
        sleep 15
    done
    res=$(remote_job setup /work/remote_setup.sh); echo "$res"
fi
echo "$res" | grep -q SETUP_OK || die "remote_setup chưa OK (xem /work/logs/setup.log trên VM)"
if [ "$DATA" = 1 ]; then
    wait "$SYNC_PID"; grep -q SYNC_OK "$CFG.sync" || die "rsync dữ liệu/code lỗi: $(tail -2 "$CFG.sync")"
    log "đã chép public test (/work/data, /work/data20) + docker-submit"
fi

# 3. Tùy chọn: tải image .tar.gz từ Drive và docker load
if [ -n "$GDRIVE" ]; then
    log "tải image từ Drive ($GDRIVE) + docker load"
    res=$(remote_job load "cd /work && curl -sSL -o img.tar.gz 'https://drive.usercontent.google.com/download?id=$GDRIVE&export=download&confirm=t' && md5sum img.tar.gz && pigz -dc img.tar.gz | docker load && rm img.tar.gz && docker images")
    echo "$res"; echo "$res" | grep -q "EXIT=0" || die "tải / load image lỗi (xem /work/logs/load.log)"
fi

# 4. Tóm tắt
R 'nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; echo "$(nproc) CPU, $(free -g | awk "/Mem/{print \$2}") GB RAM, đĩa trống $(df -h / | awk "NR==2{print \$4}")"'
vastai show instance "$ID" --raw | python3 -c 'import json,sys;d=json.load(sys.stdin);print("IP %s $%.3f/h" % (d.get("public_ipaddr"), d.get("dph_total") or 0))'
n=$(vastai show instances --raw | python3 -c 'import json,sys;print(sum(d.get("actual_status")=="running" for d in json.load(sys.stdin)))')
[ "$n" -gt 1 ] && log "CẢNH BÁO: đang chạy $n máy; zac-vast trỏ máy mới nhất. Muốn cố định thì sửa 'auto' → $ID trong ~/.ssh/config"
log "VAST_UP_OK $ID"
