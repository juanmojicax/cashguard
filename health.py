"""
System health monitor: watchdog pings, FPS tracking, disk guard, and daily heartbeat.
"""

import logging
import os
import shutil
import socket
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import psutil

log = logging.getLogger(__name__)


def _sd_notify(message: str) -> None:
    """Send a notification to systemd via the NOTIFY_SOCKET."""
    sock_path = os.environ.get("NOTIFY_SOCKET", "")
    if not sock_path:
        return
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            addr = ("\0" + sock_path[1:]) if sock_path.startswith("@") else sock_path
            s.connect(addr)
            s.sendall(message.encode())
    except Exception:
        pass


class HealthMonitor:
    FPS_WINDOW       = 100       # rolling frame count for FPS average
    NO_FRAME_TIMEOUT = 10.0      # seconds before camera is considered failed
    CAMERA_FAIL_THRESHOLD = 3    # consecutive failures before alert
    MIN_FREE_GB      = 1.0       # trigger cleanup below this
    TARGET_FREE_GB   = 2.0       # clean until this much free

    def __init__(self, config: dict, emailer: Any, storage: Any) -> None:
        h_cfg = config.get("health", {})
        self._watchdog_interval = h_cfg.get("watchdog_interval_sec", 30)
        self._heartbeat_hour    = h_cfg.get("heartbeat_hour", 6)
        self._clip_dir          = Path(config.get("clip_dir", "/data/cashguard/clips"))
        self._model_version     = config.get("model_version", "unknown")
        self._emailer           = emailer
        self._storage           = storage

        self._frame_times: deque = deque(maxlen=self.FPS_WINDOW)
        self._last_frame_time: float = time.time()
        self._camera_fail_count: int = 0
        self._camera_ok: bool = True

        self._start_time: float = time.time()
        self._last_heartbeat_day: int = -1
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="health-monitor")
        self._thread.start()
        log.info("HealthMonitor started")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        log.info("HealthMonitor stopped")

    # ------------------------------------------------------------------
    # Called from main loop each frame
    # ------------------------------------------------------------------

    def record_frame(self, timestamp: float) -> None:
        with self._lock:
            self._frame_times.append(timestamp)
            self._last_frame_time = timestamp
            self._camera_fail_count = 0
            self._camera_ok = True

    # ------------------------------------------------------------------
    # Background loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        last_watchdog = time.time()
        last_camera_check = time.time()

        while self._running:
            time.sleep(1.0)
            now = time.time()

            # Watchdog ping
            if now - last_watchdog >= self._watchdog_interval:
                _sd_notify("WATCHDOG=1")
                last_watchdog = now
                log.debug("Watchdog ping sent")

            # Camera liveness check
            if now - last_camera_check >= 5.0:
                self._check_camera(now)
                last_camera_check = now

            # Disk space check (every 60s)
            if int(now) % 60 == 0:
                self._check_disk()

            # Daily heartbeat
            local_hour = time.localtime(now).tm_hour
            today = time.localtime(now).tm_yday
            if local_hour == self._heartbeat_hour and today != self._last_heartbeat_day:
                self._last_heartbeat_day = today
                self._send_heartbeat()

    # ------------------------------------------------------------------
    # Camera monitor
    # ------------------------------------------------------------------

    def _check_camera(self, now: float) -> None:
        with self._lock:
            last = self._last_frame_time
        if now - last > self.NO_FRAME_TIMEOUT:
            self._camera_fail_count += 1
            self._camera_ok = False
            log.error("Camera appears dead — no frames for %.0fs (fail #%d)",
                      now - last, self._camera_fail_count)
            if self._camera_fail_count > self.CAMERA_FAIL_THRESHOLD:
                log.critical("Camera failed repeatedly — alerting")
                try:
                    stats = self.get_stats()
                    self._emailer.send_heartbeat({
                        **stats,
                        "camera_status": "FAILED",
                    })
                except Exception:
                    log.exception("Failed to send camera-fail alert")
                self._camera_fail_count = 0  # reset circuit breaker

    # ------------------------------------------------------------------
    # Disk monitor
    # ------------------------------------------------------------------

    def _check_disk(self) -> None:
        try:
            usage = shutil.disk_usage(str(self._clip_dir))
            free_gb = usage.free / 1_073_741_824
            if free_gb < self.MIN_FREE_GB:
                log.warning("Low disk space: %.2f GB free — cleaning old clips", free_gb)
                self._cleanup_oldest_clips()
        except OSError:
            log.warning("Cannot check disk usage for %s", self._clip_dir)

    def _cleanup_oldest_clips(self) -> None:
        clips = sorted(
            self._clip_dir.rglob("*.mp4"),
            key=lambda p: p.stat().st_mtime,
        )
        for clip in clips:
            try:
                usage = shutil.disk_usage(str(self._clip_dir))
                if usage.free / 1_073_741_824 >= self.TARGET_FREE_GB:
                    break
                log.info("Deleting old clip: %s", clip)
                clip.unlink()
            except OSError as exc:
                log.warning("Could not delete clip %s: %s", clip, exc)

    # ------------------------------------------------------------------
    # Heartbeat
    # ------------------------------------------------------------------

    def _send_heartbeat(self) -> None:
        log.info("Sending daily heartbeat email")
        try:
            stats = self.get_stats()
            self._storage.log_health(stats)
            self._emailer.send_heartbeat(stats)
        except Exception:
            log.exception("Failed to send heartbeat")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        now = time.time()
        with self._lock:
            times = list(self._frame_times)

        if len(times) >= 2:
            span = times[-1] - times[0]
            avg_fps = (len(times) - 1) / span if span > 0 else 0.0
        else:
            avg_fps = 0.0

        try:
            usage = shutil.disk_usage(str(self._clip_dir))
            used_gb  = (usage.total - usage.free) / 1_073_741_824
            total_gb = usage.total / 1_073_741_824
        except OSError:
            used_gb = total_gb = 0.0

        alerts_24h = 0
        try:
            alerts_24h = self._storage.count_alerts_since(now - 86_400)
        except Exception:
            pass

        return {
            "uptime_hours":    (now - self._start_time) / 3600,
            "avg_fps":         round(avg_fps, 2),
            "alerts_24h":      alerts_24h,
            "storage_used_gb": round(used_gb, 3),
            "storage_total_gb": round(total_gb, 1),
            "camera_status":   "ok" if self._camera_ok else "failed",
            "model_version":   self._model_version,
            "last_alert_time": "unknown",
        }
