"""Weekly Kaggle GPU quota of every account in the `kaggle-acc` pool (read-only API call, nothing is started).

    python3 notebook-kaggle/kaggle_quota.py            # all accounts, most hours left first
    python3 notebook-kaggle/kaggle_quota.py --need 14  # also mark which accounts can fit a 14 h notebook
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

CHILD = """
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
api = KaggleApi(); api.authenticate()
with api.build_kaggle_client() as kaggle:
    r = kaggle.kernels.kernels_api_client.get_accelerator_quota_statistics(ApiGetAcceleratorQuotaStatisticsRequest())
q = r.gpu_quota
h = lambda t: t.total_seconds() / 3600 if t else 0.0
print('QUOTA', h(q.time_used), h(q.time_reserved), h(q.total_time_allowed), r.quota_refresh_time)
"""


def kaggle_python() -> str:
    # The kaggle CLI lives in its own tool venv; its shebang names the interpreter that has kagglesdk.
    exe = shutil.which("kaggle")
    if not exe:
        raise SystemExit("kaggle CLI not found")
    first = Path(exe).read_text(errors="replace").splitlines()[0]
    return first[2:].strip() if first.startswith("#!") else sys.executable


def accounts() -> list[str]:
    out = subprocess.run(["kaggle-acc", "list"], capture_output=True, text=True, check=True).stdout
    return re.findall(r"^\s*\d+\.\s+(\S+)", out, re.M)


def quota(user: str, py: str) -> tuple[float, float, float, str] | str:
    p = subprocess.run(["kaggle-acc", "run", user, py, "-I", "-c", CHILD], capture_output=True, text=True, timeout=120)
    m = re.search(r"^QUOTA (\S+) (\S+) (\S+) (.+)$", p.stdout, re.M)
    if not m:
        lines = (p.stderr or p.stdout).strip().splitlines()
        return lines[-1] if lines else "no output"
    return float(m[1]), float(m[2]), float(m[3]), m[4]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--need", type=float, default=None, help="GPU hours the notebook needs")
    args = ap.parse_args()
    py = kaggle_python()
    rows, errors, reset = [], [], None
    for user in accounts():
        q = quota(user, py)
        if isinstance(q, str):
            errors.append((user, q))
            continue
        used, running, allowed, reset = q
        rows.append((allowed - used - running, used, running, allowed, user))
    for left, used, running, allowed, user in sorted(rows, reverse=True):
        fit = "" if args.need is None else ("  OK" if left >= args.need else "  thiếu")
        print(f"{user:16s} còn {left:5.1f} h | dùng {used:4.1f} + đang chạy {running:4.1f} / {allowed:4.1f} h{fit}")
    for user, err in errors:
        print(f"{user:16s} lỗi: {err}")
    print("reset:", reset)


if __name__ == "__main__":
    main()
