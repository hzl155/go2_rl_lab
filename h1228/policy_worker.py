"""Single outstanding inference request. Only the parent process has DDS access."""
from pathlib import Path
import os
from multiprocessing.connection import Pipe, Connection
import subprocess
import sys

import numpy as np


class PolicyWorker:
    def __init__(self, cpu, command_timeout):
        self.command_timeout = command_timeout
        requests, self.send = Pipe(duplex=False)
        self.receive, replies = Pipe(duplex=False)
        self.last_compute_ms = 0.
        try:
            with requests, replies:
                fds = (requests.fileno(), replies.fileno())
                self.process = subprocess.Popen(
                    [sys.executable, "-Bu", str(Path(__file__).resolve()), *map(str, fds),
                     str(cpu if cpu is not None else -1)], pass_fds=fds, start_new_session=True)
            if self._read(45.) != b"ready":
                raise RuntimeError("DR V1 inference worker failed to start")
        except BaseException:
            self.close()
            raise

    def _read(self, timeout=None):
        if timeout is None:
            timeout = self.command_timeout
        if not self.receive.poll(timeout):
            raise TimeoutError("DR V1 inference worker did not respond")
        return self.receive.recv_bytes(128)

    def eval(self):
        return self

    def reset(self):
        self.send.send_bytes(b"reset")
        if self._read() != b"ok":
            raise RuntimeError("DR V1 history reset failed")

    def step(self, obs, z):
        if obs.shape != (45,) or z.shape != (18, 32):
            raise ValueError("Unexpected policy input dimensions")
        self.send.send_bytes(obs.astype(np.float32, copy=False).tobytes() +
                          z.astype(np.float32, copy=False).tobytes())
        result = self._read()
        if len(result) != 13 * 4:
            raise RuntimeError("DR V1 inference worker failed or disconnected")
        values = np.frombuffer(result, np.float32)
        self.last_compute_ms = float(values[12])
        return values[:12].copy()

    def close(self):
        self.send.close()
        self.receive.close()
        if hasattr(self, "process"):
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def serve(requests, replies, cpu):
    if cpu >= 0:
        os.sched_setaffinity(0, {cpu})
    import time
    import torch
    import adapter

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = torch.jit.load(str(adapter.ROOT / "policy.pt"), map_location="cpu").eval()
    model = torch.jit.freeze(model, preserved_attrs=["reset"])
    with torch.inference_mode():
        model.reset()
        for _ in range(20):
            model(torch.zeros(1, 45), torch.ones(1, 576))
        model.reset()
        replies.send_bytes(b"ready")
        output = np.empty(13, np.float32)
        while True:
            try:
                payload = requests.recv_bytes(4096)
            except EOFError:
                return
            if payload == b"reset":
                model.reset()
                replies.send_bytes(b"ok")
                continue
            start = time.monotonic()
            data = np.frombuffer(payload, np.float32).copy()
            rays = adapter.depth_ranges(data[45:].reshape(18, 32))
            action = model(torch.from_numpy(data[None, :45]), torch.from_numpy(rays[None]))
            if tuple(action.shape) != (1, 12):
                raise ValueError("Expected 12 actions")
            output[:12] = action.numpy()[0]
            output[12] = (time.monotonic() - start) * 1000
            replies.send_bytes(output.tobytes())


if __name__ == "__main__":
    with Connection(int(sys.argv[1]), writable=False) as requests, \
            Connection(int(sys.argv[2]), readable=False) as replies:
        serve(requests, replies, int(sys.argv[3]))
