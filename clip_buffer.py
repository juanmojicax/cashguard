"""
Rolling frame ring-buffer and H.264 clip extractor.
Thread-safe: the main loop pushes frames while the state engine extracts clips.
"""

import logging
import os
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


class ClipBuffer:
    JPEG_QUALITY: int = 85

    def __init__(self, config: dict) -> None:
        det = config.get("detection", {})
        fps              = config.get("camera_fps", 30)
        buf_seconds      = det.get("ring_buffer_seconds", 30)
        self._clip_dir   = Path(config.get("clip_dir", "/data/cashguard/clips"))
        self._max_clip_mb = config.get("storage", {}).get("max_clip_size_mb", 15)

        maxlen = int(buf_seconds * fps)
        self._buf: deque[Tuple[float, bytes]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._fps  = fps
        log.info("ClipBuffer initialised: %d frames (%.0fs @ %dfps)", maxlen, buf_seconds, fps)

    # ------------------------------------------------------------------
    # Frame ingestion
    # ------------------------------------------------------------------

    def push(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.JPEG_QUALITY])
        if not ok:
            log.warning("JPEG encode failed — frame dropped from buffer")
            return
        ts = time.time()
        with self._lock:
            self._buf.append((ts, buf.tobytes()))

    # ------------------------------------------------------------------
    # Clip extraction
    # ------------------------------------------------------------------

    def extract_clip(
        self,
        event_id: str,
        event_time: float,
        pre_seconds: float = 10.0,
        post_seconds: float = 8.0,
    ) -> Optional[str]:
        """
        Extract a clip from event_time-pre_seconds to event_time+post_seconds.
        Called post_seconds after the alert so the buffer has captured post-event footage.
        Returns the path to the H.264 .mp4 file, or None on failure.
        """
        clip_start = event_time - pre_seconds
        clip_end   = event_time + post_seconds

        with self._lock:
            frames = [(ts, data) for ts, data in self._buf if clip_start <= ts <= clip_end]

        if not frames:
            log.warning("ClipBuffer: no frames in window [%.1f, %.1f]", clip_start, clip_end)
            return None

        actual_start = frames[0][0]
        actual_end   = frames[-1][0]
        duration     = actual_end - actual_start
        log.info("Extracting clip: %d frames  %.1fs  event_id=%s", len(frames), duration, event_id)

        # Output directory: /data/cashguard/clips/YYYY-MM-DD/
        date_str  = time.strftime("%Y-%m-%d", time.localtime(event_time))
        out_dir   = self._clip_dir / date_str
        out_dir.mkdir(parents=True, exist_ok=True)

        # Write raw frames to a temp .avi, then re-encode to H.264 .mp4
        tmp_avi = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as f:
                tmp_avi = f.name

            # Decode first frame to get dimensions
            first_frame = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
            if first_frame is None:
                log.error("Cannot decode first frame for clip")
                return None
            h, w = first_frame.shape[:2]

            writer = cv2.VideoWriter(
                tmp_avi,
                cv2.VideoWriter_fourcc(*"mp4v"),
                self._fps,
                (w, h),
            )
            for _, data in frames:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    writer.write(img)
            writer.release()

            # Re-encode with ffmpeg to H.264
            out_mp4 = str(out_dir / f"{event_id}.mp4")
            ok = self._ffmpeg_encode(tmp_avi, out_mp4)
            if not ok:
                return None

            size_mb = os.path.getsize(out_mp4) / 1_048_576
            log.info("Clip saved: %s  %.1f MB  %.1fs", out_mp4, size_mb, duration)
            return out_mp4

        except Exception:
            log.exception("Error during clip extraction")
            return None
        finally:
            if tmp_avi and os.path.exists(tmp_avi):
                os.unlink(tmp_avi)

    # ------------------------------------------------------------------
    # ffmpeg helpers
    # ------------------------------------------------------------------

    def _ffmpeg_encode(self, src: str, dst: str, crf: int = 23, scale: str = "") -> bool:
        vf = f"scale={scale}" if scale else ""
        cmd = ["ffmpeg", "-y", "-i", src]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-c:v", "libx264", f"-crf", str(crf), "-preset", "fast",
                "-movflags", "+faststart", dst]
        try:
            result = subprocess.run(
                cmd, capture_output=True, timeout=120
            )
            if result.returncode != 0:
                log.error("ffmpeg error: %s", result.stderr.decode(errors="replace")[-500:])
                return False
            return True
        except subprocess.TimeoutExpired:
            log.error("ffmpeg timed out encoding %s", src)
            return False
        except FileNotFoundError:
            log.error("ffmpeg not found — install ffmpeg on the system")
            return False

    def compress_clip(self, path: str) -> str:
        """Re-encode clip to 480p crf=28 if it exceeds max_clip_size_mb. Returns new path."""
        size_mb = os.path.getsize(path) / 1_048_576
        if size_mb <= self._max_clip_mb:
            return path
        log.info("Clip %.1f MB exceeds limit %.0f MB — compressing to 480p", size_mb, self._max_clip_mb)
        compressed = path.replace(".mp4", "_compressed.mp4")
        ok = self._ffmpeg_encode(path, compressed, crf=28, scale="854:480")
        if ok:
            os.unlink(path)
            return compressed
        return path  # fall back to original if compression fails
