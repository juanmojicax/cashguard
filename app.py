"""
CashGuard main entry point.
Initialises all components, starts the camera, and runs the main capture loop.
"""

import argparse
import logging
import os
import queue
import signal
import sys
import time
from pathlib import Path

import yaml

from clip_buffer import ClipBuffer
from detector import Detector
from emailer import Emailer
from health import HealthMonitor, _sd_notify
from pos_adapter import POSAdapter
from roi_manager import ROIManager
from state_engine import StateEngine
from storage import Storage
from tracker import Tracker


# ---------------------------------------------------------------------------
# Config + logging
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def configure_logging(config: dict) -> None:
    log_path  = config.get("log_path", "/data/cashguard/logs/cashguard.log")
    log_level = os.environ.get("CASHGUARD_LOG_LEVEL", "INFO").upper()

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    fmt = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path),
    ]
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format=fmt,
        handlers=handlers,
        force=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="CashGuard register monitoring")
    parser.add_argument("--config", default="/opt/cashguard/config/config.yaml",
                        help="Path to config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    configure_logging(config)
    log = logging.getLogger("cashguard.main")
    log.info("CashGuard starting  config=%s", args.config)

    _stop = False

    def _handle_signal(signum, frame):
        nonlocal _stop
        log.info("Signal %d received — shutting down", signum)
        _stop = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT,  _handle_signal)

    # --- Component wiring ---
    storage      = Storage(config)
    emailer      = Emailer(config)
    roi_manager  = ROIManager(config)
    clip_buffer  = ClipBuffer(config)
    detector     = Detector(config)
    tracker      = Tracker(config)
    alert_queue  = queue.Queue()
    state_engine = StateEngine(config, clip_buffer, emailer, storage, alert_queue, roi_manager)
    pos_adapter  = POSAdapter(config, state_engine.on_pos_event)
    health       = HealthMonitor(config, emailer, storage)

    # --- Start background components ---
    pos_adapter.start()
    health.start()
    state_engine.start()

    # --- Camera ---
    cam_backend     = config.get("camera_backend", "picamera2")
    cam_res         = config.get("camera_resolution", [640, 480])
    cam_fps         = config.get("camera_fps", 30)
    cam_cfg_section = config.get("camera", {})

    picam2 = None
    cap    = None  # cv2.VideoCapture — v4l2 backend only

    if cam_backend == "v4l2":
        try:
            import cv2 as _cv2
            cam_device = config.get("camera_device", 0)
            cap = _cv2.VideoCapture(cam_device)
            cap.set(_cv2.CAP_PROP_FRAME_WIDTH,  cam_res[0])
            cap.set(_cv2.CAP_PROP_FRAME_HEIGHT, cam_res[1])
            cap.set(_cv2.CAP_PROP_FPS, cam_fps)
            # MJPG reduces USB 2.0 bandwidth and sustains 30 fps on UVC cameras
            cap.set(_cv2.CAP_PROP_FOURCC, _cv2.VideoWriter_fourcc(*"MJPG"))
            if not cap.isOpened():
                log.critical("Failed to open v4l2 camera device %s", cam_device)
                sys.exit(1)
            log.info("USB camera opened: device=%s %dx%d @ %dfps",
                     cam_device, cam_res[0], cam_res[1], cam_fps)
        except ImportError:
            log.critical("opencv-python not installed — required for v4l2 backend")
            sys.exit(1)
        except Exception as exc:
            log.critical("Failed to initialise USB camera: %s", exc)
            sys.exit(1)

        def _capture_frame():
            ret, bgr = cap.read()
            if not ret:
                return None
            return _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)

    else:  # picamera2 — CSI ribbon cable cameras
        try:
            from picamera2 import Picamera2
            from libcamera import controls as libcamera_controls

            picam2 = Picamera2()
            cam_cfg = picam2.create_video_configuration(
                main={"format": "RGB888", "size": (cam_res[0], cam_res[1])},
                controls={"FrameRate": cam_fps},
            )
            picam2.configure(cam_cfg)
            picam2.start()

            # Camera Module 3 has PDAF autofocus — lock it for fixed mounts to
            # prevent inter-frame hunting that blurs detections.
            af_settle = cam_cfg_section.get("af_settle_seconds", 3)
            log.info("Autofocus settling for %ds (fixed mount lock)...", af_settle)
            picam2.set_controls({"AfMode": libcamera_controls.AfModeEnum.Continuous})
            time.sleep(af_settle)
            picam2.set_controls({"AfMode": libcamera_controls.AfModeEnum.Manual})
            log.info("Focus locked — lens will not hunt during operation")

        except ImportError:
            log.critical("picamera2 not available — set camera_backend: v4l2 for USB cameras")
            sys.exit(1)
        except Exception as exc:
            log.critical("Failed to initialise camera: %s", exc)
            sys.exit(1)

        def _capture_frame():
            return picam2.capture_array()

    _sd_notify("READY=1")
    log.info("Camera started (%s): %dx%d @ %d fps", cam_backend, cam_res[0], cam_res[1], cam_fps)

    stride              = config.get("inference_stride", 2)
    watchdog_interval   = config.get("health", {}).get("watchdog_interval_sec", 30)
    frame_count: int    = 0
    last_watchdog: float = time.time()

    try:
        while not _stop:
            frame = _capture_frame()
            if frame is None:
                log.error("Camera read failed — skipping frame")
                continue
            now = time.time()

            clip_buffer.push(frame)
            health.record_frame(now)

            if frame_count % stride == 0:
                detections = detector.detect(frame)
                tracks     = tracker.update(detections, frame.shape)
                state_engine.update(tracks, detections, now)

            frame_count += 1

            if now - last_watchdog >= watchdog_interval:
                _sd_notify("WATCHDOG=1")
                last_watchdog = now

    finally:
        log.info("Main loop exited — tearing down")
        _sd_notify("STOPPING=1")
        if picam2 is not None:
            picam2.stop()
        if cap is not None:
            cap.release()
        state_engine.stop()
        pos_adapter.stop()
        health.stop()
        log.info("CashGuard stopped cleanly")


# ---------------------------------------------------------------------------
import threading  # noqa: E402

if __name__ == "__main__":
    main()
