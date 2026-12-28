"""Per-run deployment logs. Keep policy CSV writes off the control loop."""
import csv
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
import traceback

LOG_ROOT = Path(__file__).resolve().parent / "logs"


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def session(mode):
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now().strftime("%Y%m%d_%H%M%S_") + mode + "_"
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=LOG_ROOT))
    with (directory / "run.log").open("x", encoding="utf-8", buffering=1) as log, \
            redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        print("Log directory:", directory)
        print("Arguments:", sys.argv[1:])
        try:
            yield directory
        except BaseException:
            traceback.print_exc(file=log)
            raise


class PolicyLog:
    def __init__(self, directory, names):
        self.path = directory / "policy.csv"
        self.fields = ["time_s", "phase", "tick", "result", "input_age_ms", "depth_age_ms",
                       "step_ms", "vx", "vy", "yaw_rate", "gyro_x", "gyro_y", "gyro_z"]
        for field in ("q_rad", "dq_rad_s", "action", "target_rad"):
            self.fields.extend(name + "_" + field for name in names)
        self.fields.append("worker_compute_ms")
        self.rows = queue.Queue(maxsize=512)
        self.done = threading.Event()
        self.dropped = 0
        self.start = time.monotonic()
        self.thread = threading.Thread(target=self._write, name="policy-csv", daemon=True)

    def __enter__(self):
        self.file = self.path.open("x", encoding="utf-8", newline="")
        self.thread.start()
        return self

    def record(self, phase, state, result, stamp, depth_stamp, step_start, now, cmd, action, target, compute_ms):
        row = (now-self.start, phase, state.tick, result, (now-stamp)*1000,
               (now-depth_stamp)*1000, (now-step_start)*1000, *cmd, *state.gyro,
               *state.q, *state.dq, *action, *target, compute_ms)
        try:
            self.rows.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        writer = csv.writer(self.file)
        writer.writerow(self.fields)
        self.file.flush()
        last = time.monotonic()
        while not self.done.is_set() or not self.rows.empty():
            try:
                row = self.rows.get(timeout=.2)
            except queue.Empty:
                self.file.flush()
                continue
            writer.writerow(row)
            if time.monotonic() - last >= .5:
                self.file.flush()
                last = time.monotonic()

    def __exit__(self, *args):
        self.done.set()
        self.thread.join()
        self.file.close()
        if self.dropped:
            print("Dropped policy log rows:", self.dropped, file=sys.stderr)
