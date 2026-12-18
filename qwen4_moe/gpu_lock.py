"""Cross-process file lock for serializing RTX 3060 12 GB GPU benchmarks across subagents."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

LOCK_PATH = Path(r"E:\tmp\gpu_bench.lock")


@contextmanager
def gpu_lock(owner: str = "agent", timeout_s: float = 900.0, stale_s: float = 600.0) -> Iterator[None]:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    fd = None
    while True:
        try:
            fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, f"{owner}|pid={os.getpid()}|ts={time.time():.1f}\n".encode("utf-8"))
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            # Auto-reclaim stale lock if older than stale_s
            try:
                if (time.time() - LOCK_PATH.stat().st_mtime) > stale_s:
                    LOCK_PATH.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if (time.perf_counter() - t0) > timeout_s:
                raise TimeoutError(f"Timed out waiting for GPU lock {LOCK_PATH}")
            time.sleep(2.0)
    try:
        yield
    finally:
        try:
            LOCK_PATH.unlink(missing_ok=True)
        except OSError:
            pass
