# -*- coding: utf-8 -*-
"""
runlog.py
---------
Run logging for every pipeline script: the complete console transcript
(stdout + stderr, including tracebacks) is mirrored to a timestamped file in
Code/logs/, together with a header (time, script, argv, versions) and a
footer (end time, duration).

Usage — first thing in main(), after argparse:

    import runlog
    log_path = runlog.start("01_perturbation_sensitivity", tag=args.synth)

Every print() after that lands both on the console and in
    logs/YYYYMMDD_HHMMSS_<script>[_<tag>]_pid<PID>.log

Notes:
  * Each process logs to its own file: a FluidSynth supervisor and its worker
    subprocesses produce separate logs (the worker's tag should differ).
  * OS-level C-library output that bypasses Python's sys.stderr (e.g. the
    FluidSynth device spam) does not pass through the tee — by design.
"""

from __future__ import annotations

import atexit
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).parent / "logs"

_started: Path | None = None
_t0: float = 0.0


class _Tee:
    """Write-through wrapper: console stream + log file."""

    def __init__(self, stream, fh):
        self._stream = stream
        self._fh = fh

    def write(self, data):
        try:
            self._stream.write(data)
        except OSError:               # console handle can be invalidated by
            pass                      # native libraries (see WinError 6 note
        try:                          # in the analysis scripts) — the log
            self._fh.write(data)      # file keeps the full transcript
            self._fh.flush()
        except ValueError:            # log file already closed at interpreter exit
            pass
        return len(data)

    def flush(self):
        try:
            self._stream.flush()
        except OSError:
            pass
        try:
            self._fh.flush()
        except ValueError:
            pass

    def isatty(self):
        return getattr(self._stream, "isatty", lambda: False)()

    def fileno(self):
        return self._stream.fileno()

    def reconfigure(self, **kwargs):
        if hasattr(self._stream, "reconfigure"):
            self._stream.reconfigure(**kwargs)


def start(script: str, tag: str = "") -> Path:
    """Begin mirroring stdout/stderr to a new log file. Returns its path.
    Calling twice in one process is a no-op (returns the first log)."""
    global _started, _t0
    if _started is not None:
        return _started

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name  = f"{stamp}_{script}" + (f"_{tag}" if tag else "") + f"_pid{__import__('os').getpid()}.log"
    path  = LOG_DIR / name

    # utf-8-sig (BOM) so Windows tools display unicode correctly by default
    fh = open(path, "w", encoding="utf-8-sig", newline="")
    sys.stdout = _Tee(sys.stdout, fh)
    sys.stderr = _Tee(sys.stderr, fh)

    _started = path
    _t0 = time.time()

    print("=" * 70)
    print(f"  RUN LOG  {path.name}")
    print(f"  started  : {datetime.now().isoformat(timespec='seconds')}")
    print(f"  script   : {script}" + (f"  (tag: {tag})" if tag else ""))
    print(f"  argv     : {' '.join(sys.argv)}")
    print(f"  python   : {sys.version.split()[0]}  ({platform.platform()})")
    try:
        import numpy
        print(f"  numpy    : {numpy.__version__}")
    except ImportError:
        pass
    # Report torch ONLY if the calling script has already imported it. This
    # banner must never pay for a cold torch/CUDA import: on Windows that
    # costs tens of seconds (torch.cuda.is_available() also initialises the
    # driver) and is pure waste for the post-processing scripts 03 and 05-08,
    # which never touch torch. The render scripts 01/02/04 import torch at
    # module level, so their banners are unaffected.
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            gpu = (f"  cuda={torch.version.cuda}"
                   if torch.cuda.is_available() else "  (cpu)")
        except Exception:
            gpu = ""
        print(f"  torch    : {torch.__version__}{gpu}")
    print("=" * 70)

    def _footer():
        dur = time.time() - _t0
        print(f"\n  RUN END  {datetime.now().isoformat(timespec='seconds')}  "
              f"(duration {int(dur // 60)}m{int(dur % 60):02d}s)")
        try:
            fh.close()
        except Exception:
            pass

    atexit.register(_footer)
    return path
