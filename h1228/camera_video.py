"""Optional D435i video. Recording never waits for the encoder in the camera callback."""
import csv
import os
import queue
import subprocess
import threading
import time

import numpy as np


class CameraVideo:
    def __init__(self, directory, rgb=False, show=False):
        self.rgb, self.show = rgb, show
        self.fps = 30 if rgb else 15
        self.path = directory / ("rgb.mp4" if rgb else "depth.mp4")
        self.frames = queue.Queue(maxsize=8)
        self.done = threading.Event()
        self.preview = self.error = None
        self.written = self.dropped = 0
        self.start = None
        self.previous_slot = -1
        self.last_valid = True

    def __enter__(self):
        import cv2
        cv2.setNumThreads(1)
        if self.show and not os.getenv("DISPLAY"):
            raise RuntimeError("No desktop display detected. Omit --show-camera to record headlessly.")
        self.encoder = subprocess.Popen([
            "nice", "-n", "10", "gst-launch-1.0", "-q", "fdsrc", "fd=0", "!",
            "rawvideoparse", "format=bgr", "width=848", "height=480", f"framerate={self.fps}/1",
            "!", "videoconvert", "!", "video/x-raw,format=I420", "!", "x264enc",
            "speed-preset=ultrafast", "tune=zerolatency", "threads=1", "bitrate=3500",
            "key-int-max=30", "!", "h264parse", "!", "mp4mux", "faststart=true",
            "!", "filesink", "location=" + str(self.path)
        ], stdin=subprocess.PIPE, start_new_session=True)
        self.thread = threading.Thread(target=self._encode, name="video", daemon=True)
        self.thread.start()
        print("Recording:", self.path)
        return self

    def submit(self, image, timestamp, number, crop=None, valid=True):
        if self.error:
            return
        if self.start is None:
            self.start = timestamp
        slot = round((timestamp-self.start)*self.fps)
        # Preserve the first bad crop even if it falls between video frames.
        fault = self.last_valid and not valid
        self.last_valid = valid
        if slot <= self.previous_slot and not fault:
            return
        self.previous_slot = slot
        try:
            self.frames.put_nowait((image.copy(), timestamp, number, crop))
        except queue.Full:
            self.dropped += 1

    def _render(self, raw, crop):
        import cv2
        z, rect, scale, threshold = crop
        fraction = np.count_nonzero(np.isfinite(z) & (z > 0)) / z.size
        # A fixed colour scale permits frame-to-frame comparison.
        gray = cv2.convertScaleAbs(raw, alpha=255*scale/2.5)
        image = cv2.applyColorMap(255-gray, cv2.COLORMAP_TURBO)
        image[raw == 0] = 0
        ink = (90, 245, 120) if fraction >= threshold else (60, 60, 255)
        cv2.rectangle(image, rect[:2], rect[2:], ink, 2)
        cv2.rectangle(image, (0, 0), (847, 37), (22, 23, 24), -1)
        cv2.putText(image, f"ROI valid {fraction:.1%}   warn <{threshold:.0%}", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, .62, ink, 2, cv2.LINE_AA)
        cv2.putText(image, "Near   0 - 2.5 m   Far     Black: missing", (385, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, .58, (240,240,240), 1, cv2.LINE_AA)
        return image, fraction

    def _encode(self):
        try:
            with self.path.with_suffix(".frames.csv").open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("video_frame", "camera_frame", "monotonic_s", "valid_fraction"))
                while not self.done.is_set() or not self.frames.empty():
                    try:
                        raw, stamp, number, crop = self.frames.get(timeout=.1)
                    except queue.Empty:
                        continue
                    image, fraction = (raw, None) if crop is None else self._render(raw, crop)
                    self.encoder.stdin.write(memoryview(image))
                    if self.show:
                        self.preview = image
                    writer.writerow((self.written, number, stamp, fraction))
                    self.written += 1
        except Exception as exc:
            self.error = exc
            print("Video recording failed:", exc, flush=True)
        finally:
            try:
                self.encoder.stdin.close()
            except BrokenPipeError:
                pass

    def viewing(self):
        if self.error:
            raise RuntimeError("Recording failed") from self.error
        if not self.show or self.preview is None:
            return True
        import cv2
        cv2.imshow("Go2 D435i", self.preview)
        return cv2.waitKey(1) & 255 not in (27, ord("q"))

    def __exit__(self, kind, *args):
        self.done.set()
        self.thread.join(6)
        if self.thread.is_alive():
            self.encoder.kill()
            self.thread.join(1)
        try:
            code = self.encoder.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.encoder.kill()
            code = self.encoder.wait()
        if self.show:
            import cv2
            cv2.destroyAllWindows()
        print("Video frames:", self.written, "queue drops:", self.dropped)
        if (code or self.error or not self.written) and kind is None:
            raise RuntimeError("Video did not finish successfully")

    def record_rgb(self, serial, duration):
        import pyrealsense2 as rs
        pipe, config = rs.pipeline(), rs.config()
        if serial:
            config.enable_device(serial)
        elif len(rs.context().query_devices()) != 1:
            raise RuntimeError("Connect one RealSense or specify --realsense-serial")
        config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, self.fps)
        pipe.start(config)
        try:
            for _ in range(15):
                pipe.wait_for_frames(2000)
            end = time.monotonic() + duration
            while time.monotonic() < end and self.viewing():
                frame = pipe.wait_for_frames(2000).get_color_frame()
                self.submit(np.asanyarray(frame.get_data()), time.monotonic(), frame.get_frame_number())
        finally:
            pipe.stop()
