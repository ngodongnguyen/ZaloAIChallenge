#!/usr/bin/env bash
# Export the docker image to a .tar.gz for the Test Solution, with progress.
#   bash /d/zac_docker/export.sh [image]
set -euo pipefail
export MSYS_NO_PATHCONV=1
GZIP_ONLY=0; [ "${1:-}" = "--gzip-only" ] && { GZIP_ONLY=1; shift; }
IMG=${1:-zac2026-lifemate:v1}
TAR=/d/zac_docker/zac2026_lifemate.tar
PY=/c/Users/Khai/venvs/zaic/Scripts/python.exe
rm -f "$TAR.gz"
if [ $GZIP_ONLY = 0 ]; then
rm -f "$TAR"
# expected tar size ~ sum of layer sizes (docker history)
EXPECT=$(docker history "$IMG" --format '{{.Size}}' --human=false | awk '{s+=$1} END {print s}')
echo "== 1/2 docker save ($IMG, expected ~$((EXPECT / 1024 / 1024 / 1024)) GB)"
MARK=/d/zac_docker/.export_start; touch "$MARK"
docker save -o D:/zac_docker/zac2026_lifemate.tar "$IMG" &
PID=$!
START=$(date +%s)
while kill -0 $PID 2>/dev/null; do
  sleep 5
  # docker may write to a temporary name first: size of the largest file created since the start
  SZ=$(find /d/zac_docker -maxdepth 1 -type f -newer "$MARK" -printf '%s\n' 2>/dev/null | sort -n | tail -1); SZ=${SZ:-0}
  T=$(( $(date +%s) - START )); [ $T -gt 0 ] || T=1
  awk -v s="$SZ" -v e="$EXPECT" -v t="$T" 'BEGIN { printf "\r  %6.2f GB  %5.1f%%  %6.1f MB/s  %4ds ", s/1073741824, 100*s/e, s/1048576/t, t }'
done
wait $PID || { echo; echo "docker save FAILED"; exit 1; }
SZ=$(stat -c %s "$TAR")
echo; awk -v s="$SZ" -v t="$(( $(date +%s) - START ))" 'BEGIN { printf "  done: %.2f GB in %ds\n", s/1073741824, t }'
fi
# completeness: every layer of the manifest must be inside the tar (layers may be stored gzip-compressed, so size says little)
MISSING=$(tar -xOf "$TAR" manifest.json | tr ',' '\n' | grep -o 'blobs/sha256/[0-9a-f]*' | sort -u | comm -23 - <(tar -tf "$TAR" | sort -u) | wc -l)
if [ "$MISSING" != 0 ]; then echo "tar is missing $MISSING blobs: stop"; exit 1; fi
echo "  tar complete: every manifest blob present"
echo "== 2/2 gzip -1 + md5"
"$PY" - "$(cygpath -w "$TAR")" <<'EOF'
import gzip, hashlib, os, sys, time
src = sys.argv[1]; dst = src + ".gz"; total = os.path.getsize(src)
md5 = hashlib.md5()
class Hash:
    def __init__(self, f): self.f = f
    def write(self, b): md5.update(b); return self.f.write(b)
    def flush(self): self.f.flush()
    def __getattr__(self, name): return getattr(self.f, name)
t0 = time.time(); done = 0
with open(src, "rb") as fi, open(dst, "wb") as raw:
    with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=Hash(raw), mtime=0) as gz:
        while True:
            b = fi.read(16 << 20)
            if not b: break
            gz.write(b); done += len(b)
            dt = max(time.time() - t0, 1e-6); rate = done / dt
            print(f"\r  {done / 2**30:6.2f}/{total / 2**30:.2f} GB  {100 * done / total:5.1f}%  {rate / 2**20:6.1f} MB/s  ETA {int((total - done) / rate):5d}s ", end="", flush=True)
print(f"\n  {dst}: {os.path.getsize(dst) / 2**30:.2f} GB in {int(time.time() - t0)}s")
print(f"  MD5 {md5.hexdigest()}")
os.remove(src)
EOF
