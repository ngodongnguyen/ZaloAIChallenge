"""Run plumbing shared by the LifeMate notebooks: durable JSONL shards with resume, stable sharding, config hashes,
atomic writes, input discovery under /kaggle/input and environment info."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str)


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def read_jsonl_tolerant(path) -> tuple[list[dict], int]:
    """Rows of a JSONL file written by a process that may have died mid-line. A broken *last* line is dropped
    (returns how many were dropped); a broken line in the middle means the file is corrupt -> ValueError."""
    rows, lines = [], Path(path).read_text(encoding="utf-8").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    dropped = 0
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                dropped = 1
            else:
                raise ValueError(f"{path}: corrupt line {i + 1}")
    return rows, dropped


def atomic_write_text(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def config_hash(cfg: dict, ignore=()) -> str:
    """Hash of the settings that change results (shard/output/resume keys go in `ignore`)."""
    keep = {k: v for k, v in cfg.items() if k not in ignore}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:16]


def shard_of(key: str, num_shards: int) -> int:
    """Stable shard index (does not depend on PYTHONHASHSEED or on the order of the inputs)."""
    if num_shards <= 1:
        return 0
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % num_shards


class DurableJsonl:
    """Append-only result file of one worker. First line is a header with the run hash; every record is flushed and
    fsync'ed. On reopen: a truncated last line is dropped, the file is rewritten clean, and a header with another run
    hash is refused (never mix results of different configs). done_ids() = ids whose latest record is 'completed'."""

    def __init__(self, path, run_hash: str, metadata: dict | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_hash = run_hash
        self.records: dict[str, dict] = {}
        if self.path.exists() and self.path.stat().st_size:
            rows, dropped = read_jsonl_tolerant(self.path)
            header = rows[0].get("_header") if rows else None
            if not header or header.get("run_hash") != run_hash:
                raise RuntimeError(f"{self.path} belongs to run {header and header.get('run_hash')}, not {run_hash}")
            for r in rows[1:]:
                self.records[r["id"]] = r
            if dropped:
                atomic_write_text(self.path, "\n".join(dumps(r) for r in rows) + "\n")
        else:
            atomic_write_text(self.path, dumps({"_header": {"run_hash": run_hash, "created": time.time(), **(metadata or {})}}) + "\n")
        self._f = open(self.path, "a", encoding="utf-8")

    def done_ids(self) -> set[str]:
        return {i for i, r in self.records.items() if r.get("status") == "completed"}

    def append(self, rec: dict) -> None:
        previous = self.records.get(rec["id"])
        if previous and previous.get("status") == "completed":
            if previous != rec:
                raise ValueError(f"conflicting completed record: {rec['id']}")
            return
        self._f.write(dumps(rec) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())
        self.records[rec["id"]] = rec

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


def find_split_dir(split: str, roots=("/kaggle/input",), marker: str = "public_test.jsonl", max_depth: int = 6) -> Path:
    """Directory `<...>/<split>` that holds `marker` (datasets get mounted as /kaggle/input/<slug>/<split>/<split>/...)."""
    for root in map(Path, roots):
        if not root.exists():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            p = Path(dirpath)
            if len(p.parts) - base_depth > max_depth:
                dirnames[:] = []
                continue
            if p.name == split and marker in filenames:
                return p
    raise FileNotFoundError(f"no {split}/{marker} under {list(roots)}")


def env_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "cpus": os.cpu_count()}
    try:
        info["gpus"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=20
        ).stdout.strip().splitlines()
    except Exception:
        info["gpus"] = []
    for mod in ("torch", "transformers", "vllm", "pandas"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        with open("/proc/meminfo") as f:
            info["mem_total_kb"] = int(f.readline().split()[1])
    except Exception:
        pass
    return info


def set_thread_env(threads: int = 1) -> None:
    """One BLAS/OpenMP thread per process (Kaggle has few CPUs)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, str(threads))


class Deadline:
    """Wall-clock budget of a session: stop taking new work at `stop_after_s`."""

    def __init__(self, stop_after_s: float, end_epoch=None, reserve_s=0):
        self.t0 = time.time()
        self.stop_after_s = min(stop_after_s, end_epoch - self.t0 if end_epoch is not None else stop_after_s) - reserve_s

    def elapsed(self) -> float:
        return time.time() - self.t0

    def expired(self) -> bool:
        return self.elapsed() >= self.stop_after_s

def session_deadline(cfg):
    return Deadline(float(cfg.get("session_wallclock_s", cfg.get("wallclock_s", 14400))),
                    cfg.get("session_deadline_epoch"), cfg.get("export_reserve_s", 0))


def can_start(deadline, estimate_s=0):
    return deadline.elapsed() + max(float(estimate_s), 0) < deadline.stop_after_s


class MemoryMonitor:
    """Sample this worker's nvidia-smi memory, including backend subprocesses on its visible GPU."""
    def __init__(self):
        import threading
        self.peak_mb = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self):
        while not self._stop.is_set():
            try:
                raw = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=3).stdout
                # Main worker + descendants (vLLM engine processes), excluding unrelated workers.
                parents = {os.getpid()}
                proc_parents = {}
                for p in Path("/proc").glob("[0-9]*/status"):
                    try:
                        fields = dict(l.split(":", 1) for l in p.read_text().splitlines() if ":" in l)
                        proc_parents[int(p.parent.name)] = int(fields["PPid"].strip())
                    except (OSError, ValueError, KeyError): pass
                while True:
                    new = {pid for pid, parent in proc_parents.items() if parent in parents} - parents
                    if not new: break
                    parents.update(new)
                used = sum(int(line.split(",")[1]) for line in raw.splitlines()
                           if line.strip() and int(line.split(",")[0]) in parents)
                self.peak_mb = max(self.peak_mb or 0, used)
            except (OSError, ValueError, subprocess.TimeoutExpired): pass
            self._stop.wait(.5)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=4)
        return self.peak_mb


def wait_workers(processes, cfg):
    """Stop children at the shared work deadline, leaving the export reserve to the driver."""
    import signal
    deadline=cfg.get('session_deadline_epoch')
    end=deadline-float(cfg.get('export_reserve_s',0)) if deadline is not None else None
    codes=[]
    try:
        for process,log in processes:
            try:
                process.wait(timeout=max(.01,end-time.time()) if end is not None else None)
                codes.append(process.returncode)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait();codes.append(124)
    finally:
        for process,log in processes:
            # A vLLM engine may be a descendant even after its Python coordinator exits.
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            if process.poll() is None:process.wait()
            log.close()
    return codes
