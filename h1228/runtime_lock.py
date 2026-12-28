"""Acquire before importing PyTorch so a second launch cannot disturb control."""
import fcntl
from pathlib import Path


def acquire():
    path = Path(__file__).resolve().parent / "logs" / ".dr_v1.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit("DR V1 deployment or offline check already running. Wait for it to finish.")
    return handle
