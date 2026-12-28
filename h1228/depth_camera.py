"""Latest D435 depth, in the virtual camera crop defined by interface.yaml."""
import logging
import threading
import time
import numpy as np
from adapter import sample_rectified

MAX_AGE = .080
WARN_BELOW = .60


def check_age(stamp, now):
    if not 0 <= now - stamp <= MAX_AGE:
        raise RuntimeError("Depth expired")


def valid_fraction(z):
    if z.shape != (18, 32):
        raise RuntimeError("Unexpected depth crop shape")
    return np.count_nonzero(z[np.isfinite(z)] > 0) / z.size


def validate(sample, now):
    stamp, z = sample
    check_age(stamp, now)
    if valid_fraction(z) == 0:
        raise RuntimeError("No valid depth in trained crop")
    return sample


def crop_index(shape, intrinsics):
    # Ask the supplied adapter for the exact crop mapping once per stream.
    pixels = np.arange(shape[0]*shape[1], dtype=np.int32).reshape(shape)
    return sample_rectified(pixels, *intrinsics, 1.).astype(np.intp)


class DepthCamera:
    def __init__(self, serial):
        self.serial = serial
        self.video = None
        self.diagnostic = False
        self.next_warning = 0.
        self.latest = self.error = None
        self.done = threading.Event()
        self.ready = threading.Event()

    def __enter__(self):
        import pyrealsense2 as rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.serial)
        elif len(rs.context().query_devices()) != 1:
            raise RuntimeError("Connect one RealSense or specify --realsense-serial")
        cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 60)
        profile = self.pipe.start(cfg)
        try:
            intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
            print("Depth intrinsics", intr)
            if any(abs(k) > 1e-7 for k in intr.coeffs):
                raise RuntimeError("Rectified depth required")
            self.shape = (intr.height, intr.width)
            self.indices = crop_index(self.shape, (intr.fx, intr.fy, intr.ppx, intr.ppy))
            y, x = np.unravel_index(self.indices, self.shape)
            self.rect = (int(x.min()), int(y.min()), int(x.max()), int(y.max()))
            self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
            if not np.isfinite(self.scale) or self.scale <= 0:
                raise RuntimeError("Invalid depth scale")
            self.thread = threading.Thread(target=self.worker, daemon=True)
            self.thread.start()
            if not self.ready.wait(5):
                raise RuntimeError("Depth startup timeout")
            self.read()
            return self
        except BaseException:
            self.done.set()
            self.pipe.stop()
            raise

    def worker(self):
        try:
            previous = stamp = None
            for i in range(10):
                self.pipe.wait_for_frames(2000)
            while not self.done.is_set():
                frame = self.pipe.wait_for_frames(1000).get_depth_frame()
                now = time.monotonic()
                device = frame.get_timestamp() * .001
                if previous is not None and not 0 < device - previous < .2:
                    raise RuntimeError("Depth clock stalled, reset or skipped: %.4f s" % (device - previous))
                stamp = now if previous is None else min(now, stamp + (device - previous)*1.0002)
                previous = device
                image = np.asanyarray(frame.get_data())
                if image.shape != self.shape:
                    raise RuntimeError("Depth resolution changed")
                z = image.ravel()[self.indices].astype(np.float32) * self.scale
                self.store_frame(stamp, z, image, frame.get_frame_number())
        except Exception as exc:
            self.error = exc
            self.ready.set()

    def store_frame(self, stamp, z, image, number):
        fraction = valid_fraction(z)
        # The model accepts missing rays but requires at least one valid return.
        self.latest = ((stamp, z), fraction > 0)
        self.ready.set()
        if self.video is not None:
            self.video.submit(image, stamp, number, (z, self.rect, self.scale, WARN_BELOW),
                              fraction >= WARN_BELOW)
        if fraction < WARN_BELOW and stamp >= self.next_warning:
            self.next_warning = stamp + 1.
            logging.getLogger("go2").warning("Depth frame %d: %.2f%% valid in crop", number, 100*fraction)

    def read(self):
        if self.error:
            raise self.error
        sample, valid = self.latest
        check_age(sample[0], time.monotonic())
        if not valid and not self.diagnostic:
            raise RuntimeError("No valid depth in trained crop")
        return sample

    def __exit__(self, *args):
        self.done.set()
        self.thread.join(1.2)
        self.pipe.stop()
