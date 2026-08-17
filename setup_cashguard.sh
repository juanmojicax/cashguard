#!/usr/bin/env bash
# =============================================================================
# CashGuard setup script — run as the pi user with sudo privileges.
# Idempotent: safe to run more than once.
# =============================================================================

set -euo pipefail

# ── Colour helpers ────────────────────────────────────────────────────────────
RED='\033[0;31m'; GRN='\033[0;32m'; YLW='\033[1;33m'; BLU='\033[0;34m'; NC='\033[0m'
info()  { echo -e "${BLU}[INFO]${NC}  $*"; }
ok()    { echo -e "${GRN}[OK]${NC}    $*"; }
warn()  { echo -e "${YLW}[WARN]${NC}  $*"; }
err()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }
die()   { err "$*"; exit 1; }

# ── Guard: must be run by pi (or root for the sudo calls) ────────────────────
[[ $EUID -ne 0 ]] || die "Run this script as the 'pi' user, not as root. Use 'bash setup_cashguard.sh'."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="/opt/cashguard"
DATA_DIR="/data/cashguard"
ENV_DIR="/etc/cashguard"

# =============================================================================
# STEP 1 — System update and base packages
# =============================================================================
info "Step 1 — System update and base packages"

# Tolerate a single broken third-party repo (e.g. a stale Hailo apt source
# left over from a previous run) so it doesn't abort the whole install —
# apt still updates every repo that IS reachable.
sudo apt update -qq || warn "apt update reported errors — continuing (a third-party repo may be unreachable)"
sudo apt upgrade -y -qq

sudo apt install -y \
  python3-pip python3-venv python3-dev build-essential cmake \
  git wget curl ffmpeg \
  libopencv-dev python3-opencv \
  libatlas-base-dev libhdf5-dev \
  libjpeg-dev libpng-dev libtiff-dev \
  libavcodec-dev libavformat-dev libswscale-dev \
  libv4l-dev libxvidcore-dev libx264-dev \
  libfontconfig1-dev libcairo2-dev libgdk-pixbuf2.0-dev \
  libpango1.0-dev libgtk2.0-dev libgtk-3-dev \
  gfortran sqlite3 libsqlite3-dev \
  raspi-config i2c-tools v4l-utils \
  rpicam-apps python3-picamera2

ok "Base packages installed"

# =============================================================================
# STEP 1.2 — Enable camera and PCIe Gen 2
# =============================================================================
info "Step 1.2 — Enabling camera and PCIe interfaces"

sudo raspi-config nonint do_camera 0 || warn "raspi-config do_camera failed (may already be enabled)"

CONFIG_TXT="/boot/firmware/config.txt"
[[ -f "$CONFIG_TXT" ]] || CONFIG_TXT="/boot/config.txt"

if ! grep -q "^dtparam=pciex1$" "$CONFIG_TXT" 2>/dev/null; then
  echo "dtparam=pciex1" | sudo tee -a "$CONFIG_TXT" > /dev/null
  info "Added dtparam=pciex1 to $CONFIG_TXT"
fi

if ! grep -q "^dtparam=pciex1_gen=2$" "$CONFIG_TXT" 2>/dev/null; then
  echo "dtparam=pciex1_gen=2" | sudo tee -a "$CONFIG_TXT" > /dev/null
  info "Added dtparam=pciex1_gen=2 to $CONFIG_TXT"
fi

ok "Camera and PCIe configured"

# =============================================================================
# STEP 1.3 — Hailo runtime (best-effort; skip gracefully if unavailable)
# =============================================================================
info "Step 1.3 — Installing Hailo runtime"

HAILO_KEY="/usr/share/keyrings/hailo-sw-suite.gpg"
HAILO_LIST="/etc/apt/sources.list.d/hailo-sw-suite.list"
HAILO_VERSION="4.20.0"

if [[ ! -f "$HAILO_KEY" ]]; then
  wget -qO - \
    "https://hailo.ai/linux/hailo_sw_suites_repo/hailo-sw-suite-${HAILO_VERSION}/hailo-sw-suite-repo-release.key" \
    | sudo gpg --dearmor -o "$HAILO_KEY" 2>/dev/null || warn "Hailo GPG key download failed — skipping Hailo install"
fi

if [[ -f "$HAILO_KEY" ]] && [[ ! -f "$HAILO_LIST" ]]; then
  echo "deb [signed-by=${HAILO_KEY}] https://hailo.ai/linux/hailo_sw_suites_repo/hailo-sw-suite-${HAILO_VERSION}/ bookworm main" \
    | sudo tee "$HAILO_LIST" > /dev/null
fi

if [[ -f "$HAILO_LIST" ]]; then
  sudo apt update -qq 2>/dev/null || true
  sudo apt install -y hailort hailo-tappas-core 2>/dev/null || warn "Hailo apt packages not available — Hailo backend will be unavailable"
  ok "Hailo runtime installed (or skipped)"
else
  warn "Hailo repository not configured — skipping Hailo install"
fi

# =============================================================================
# STEP 1.4 — Directory structure
# =============================================================================
info "Step 1.4 — Creating directory structure"

sudo mkdir -p \
  "$APP_DIR/config" \
  "$APP_DIR/models" \
  "$APP_DIR/scripts" \
  "$APP_DIR/dashboard/templates" \
  "$APP_DIR/systemd" \
  "$DATA_DIR/clips" \
  "$DATA_DIR/logs" \
  "$ENV_DIR"

ok "Directories created"

# =============================================================================
# STEP 2 — Write application source files
# =============================================================================
info "Step 2 — Writing application source files"

# ── requirements.txt ──────────────────────────────────────────────────────────
sudo tee "$APP_DIR/requirements.txt" > /dev/null <<'PYEOF'
ultralytics==8.3.*
onnxruntime==1.19.*
opencv-python-headless==4.10.*
numpy==1.26.*
scipy
PyYAML
lapx
Flask==3.0.*
Jinja2
requests
python-dotenv
watchdog
psutil
PYEOF

# ── detector.py ───────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/detector.py" > /dev/null <<'PYEOF'
"""
YOLOv8 inference wrapper supporting ONNX and Hailo backends.
Detections are returned with normalized bbox coordinates (0.0-1.0).
"""

import logging
import time
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

log = logging.getLogger(__name__)

CLASS_NAMES: List[str] = [
    "drawer_open",
    "drawer_closed",
    "hand_in_zone",
    "bill_visible",
    "register_surface",
]


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple  # (x1, y1, x2, y2) normalized 0.0-1.0


class Detector:
    def __init__(self, config: dict) -> None:
        self.backend = config.get("model_backend", "onnx")
        self.model_path = config.get("model_path", "/opt/cashguard/models/yolov8n.onnx")
        self.conf_threshold = config.get("conf_threshold", 0.45)
        self.iou_threshold = config.get("iou_threshold", 0.45)
        self._session = None
        self._input_name: str = ""

        if self.backend == "onnx":
            self._init_onnx()
        elif self.backend == "hailo":
            self._init_hailo()
        else:
            raise ValueError(f"Unknown model backend: {self.backend!r}")

    def _init_onnx(self) -> None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 2
        opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        out_shape = self._session.get_outputs()[0].shape
        num_classes = out_shape[1] - 4 if out_shape and len(out_shape) >= 2 else "?"
        log.info("ONNX model loaded: %s  (model classes=%s)", self.model_path, num_classes)

    def _init_hailo(self) -> None:
        raise NotImplementedError(
            "Configure Hailo backend using HailoRT SDK docs for your model"
        )

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        img = cv2.resize(frame, (640, 640))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return np.expand_dims(img, axis=0)

    def _parse_yolov8_output(self, output: np.ndarray, orig_h: int, orig_w: int) -> List[Detection]:
        pred = output[0].T  # (8400, num_classes+4)
        boxes_raw = pred[:, :4]
        class_scores = pred[:, 4:]
        best_class = np.argmax(class_scores, axis=1)
        best_conf = class_scores[np.arange(len(best_class)), best_class]
        mask = best_conf >= self.conf_threshold
        if not mask.any():
            return []
        boxes_raw = boxes_raw[mask]
        best_class = best_class[mask]
        best_conf = best_conf[mask]
        cx, cy, w, h = boxes_raw[:, 0], boxes_raw[:, 1], boxes_raw[:, 2], boxes_raw[:, 3]
        x1 = np.clip((cx - w / 2) / 640, 0.0, 1.0)
        y1 = np.clip((cy - h / 2) / 640, 0.0, 1.0)
        x2 = np.clip((cx + w / 2) / 640, 0.0, 1.0)
        y2 = np.clip((cy + h / 2) / 640, 0.0, 1.0)
        raw_dets: List[Detection] = []
        for i in range(len(best_conf)):
            cid = int(best_class[i])
            raw_dets.append(Detection(
                class_id=cid,
                class_name=CLASS_NAMES[cid % len(CLASS_NAMES)],
                confidence=float(best_conf[i]),
                bbox=(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
            ))
        return self._nms(raw_dets)

    def _nms(self, detections: List[Detection]) -> List[Detection]:
        if not detections:
            return []
        by_class: dict = {}
        for d in detections:
            by_class.setdefault(d.class_id, []).append(d)
        kept: List[Detection] = []
        for cls_dets in by_class.values():
            cls_dets.sort(key=lambda d: d.confidence, reverse=True)
            while cls_dets:
                best = cls_dets.pop(0)
                kept.append(best)
                cls_dets = [d for d in cls_dets if self._iou(best.bbox, d.bbox) < self.iou_threshold]
        return kept

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0.0:
            return 0.0
        return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        orig_h, orig_w = frame.shape[:2]
        t0 = time.perf_counter()
        if self.backend == "onnx":
            blob = self._preprocess(frame)
            outputs = self._session.run(None, {self._input_name: blob})
            dets = self._parse_yolov8_output(outputs[0], orig_h, orig_w)
        else:
            raise NotImplementedError(f"Backend {self.backend} not implemented")
        log.debug("Inference %.1f ms -> %d detections", (time.perf_counter()-t0)*1000, len(dets))
        return dets
PYEOF

# ── tracker.py ────────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/tracker.py" > /dev/null <<'PYEOF'
"""
IoU-based multi-object tracker (ByteTrack-inspired, no external dependency).
Maintains stable track IDs across frames and computes per-track velocity.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from detector import Detection

log = logging.getLogger(__name__)

_next_id: int = 1


def _alloc_id() -> int:
    global _next_id
    tid = _next_id
    _next_id += 1
    return tid


def _center(bbox: Tuple) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _iou(a: Tuple, b: Tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter)


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]
    velocity: Tuple[float, float]
    age: int
    last_seen_zone: Optional[str]
    _prev_center: Tuple[float, float] = field(default=(0.0, 0.0), repr=False)
    _missed: int = field(default=0, repr=False)


class Tracker:
    MAX_MISSED: int = 15
    MIN_IOU: float = 0.30

    def __init__(self, config: dict) -> None:
        self._tracks: List[Track] = []
        log.info("Tracker initialised")

    def update(self, detections: List[Detection], frame_shape: Tuple) -> List[Track]:
        if not detections:
            for t in self._tracks:
                t._missed += 1
            self._tracks = [t for t in self._tracks if t._missed <= self.MAX_MISSED]
            return list(self._tracks)

        n_tracks = len(self._tracks)
        n_dets = len(detections)
        iou_matrix = np.zeros((n_tracks, n_dets), dtype=np.float32)
        for ti, track in enumerate(self._tracks):
            for di, det in enumerate(detections):
                if track.class_name == det.class_name:
                    iou_matrix[ti, di] = _iou(track.bbox, det.bbox)

        matched_tracks: set = set()
        matched_dets: set = set()
        while True:
            flat_idx = int(np.argmax(iou_matrix))
            ti, di = divmod(flat_idx, n_dets)
            if iou_matrix[ti, di] < self.MIN_IOU:
                break
            track = self._tracks[ti]
            det = detections[di]
            prev_c = _center(track.bbox)
            new_c = _center(det.bbox)
            track.velocity = (new_c[0] - prev_c[0], new_c[1] - prev_c[1])
            track._prev_center = prev_c
            track.bbox = det.bbox
            track.age += 1
            track._missed = 0
            matched_tracks.add(ti)
            matched_dets.add(di)
            iou_matrix[ti, :] = -1.0
            iou_matrix[:, di] = -1.0

        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track._missed += 1

        for di, det in enumerate(detections):
            if di not in matched_dets:
                c = _center(det.bbox)
                self._tracks.append(Track(
                    track_id=_alloc_id(),
                    class_name=det.class_name,
                    bbox=det.bbox,
                    velocity=(0.0, 0.0),
                    age=1,
                    last_seen_zone=None,
                    _prev_center=c,
                ))

        self._tracks = [t for t in self._tracks if t._missed <= self.MAX_MISSED]
        return list(self._tracks)

    def is_exiting_zone(self, track: Track, zone_bbox: Tuple, zone_name: str) -> bool:
        if track.last_seen_zone != zone_name:
            return False
        cx, cy = _center(track.bbox)
        zx1, zy1, zx2, zy2 = zone_bbox
        if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
            return False
        zone_cx = (zx1 + zx2) / 2.0
        zone_cy = (zy1 + zy2) / 2.0
        dx, dy = track.velocity
        dot = dx * (zone_cx - cx) + dy * (zone_cy - cy)
        return dot < 0.0
PYEOF

# ── roi_manager.py ────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/roi_manager.py" > /dev/null <<'PYEOF'
"""
Zone management: loads zones.json, tests bbox overlap, draws overlays.
Supports hot-reload when zones.json changes on disk.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

_ZONE_COLOURS: Dict[str, tuple] = {
    "person_zone":       (200, 200,   0),
    "register_surface":  (  0, 200, 200),
    "cash_zone":         (  0,   0, 255),
    "exit_zone":         (255,   0, 200),
}
_DEFAULT_COLOUR = (180, 180, 180)


class ROIManager:
    OVERLAP_THRESHOLD: float = 0.30

    def __init__(self, config: dict) -> None:
        self._zones_path = Path(config.get("zones_path", "/opt/cashguard/config/zones.json"))
        self._zones: Dict = {}
        self._mtime: float = 0.0
        self._load()

    def _load(self) -> None:
        if not self._zones_path.exists():
            raise FileNotFoundError(f"zones.json not found: {self._zones_path}")
        with open(self._zones_path) as fh:
            data = json.load(fh)
        if "zones" not in data:
            raise ValueError("zones.json missing 'zones' key")
        self._zones = {n: z for n, z in data["zones"].items() if z.get("enabled", True)}
        self._mtime = self._zones_path.stat().st_mtime
        log.info("Loaded %d zones from %s", len(self._zones), self._zones_path)

    def _maybe_reload(self) -> None:
        try:
            mtime = self._zones_path.stat().st_mtime
            if mtime != self._mtime:
                log.info("zones.json changed — reloading")
                self._load()
        except OSError:
            pass

    def in_zone(self, bbox_norm: Tuple, zone_name: str) -> bool:
        self._maybe_reload()
        zone = self._zones.get(zone_name)
        if zone is None:
            return False
        return self._iou(bbox_norm, tuple(zone["bbox"])) > self.OVERLAP_THRESHOLD

    def zone_center(self, zone_name: str) -> Optional[Tuple[float, float]]:
        self._maybe_reload()
        zone = self._zones.get(zone_name)
        if zone is None:
            return None
        b = zone["bbox"]
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

    def get_bbox(self, zone_name: str) -> Optional[Tuple]:
        self._maybe_reload()
        zone = self._zones.get(zone_name)
        return tuple(zone["bbox"]) if zone else None

    def zone_names(self) -> list:
        self._maybe_reload()
        return list(self._zones.keys())

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        self._maybe_reload()
        h, w = frame.shape[:2]
        out = frame.copy()
        for name, zone in self._zones.items():
            x1, y1, x2, y2 = zone["bbox"]
            pt1 = (int(x1 * w), int(y1 * h))
            pt2 = (int(x2 * w), int(y2 * h))
            colour = _ZONE_COLOURS.get(name, _DEFAULT_COLOUR)
            cv2.rectangle(out, pt1, pt2, colour, 2)
            cv2.putText(out, name, (pt1[0] + 4, pt1[1] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        return out

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0.0:
            return 0.0
        return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter)
PYEOF

# ── state_engine.py ───────────────────────────────────────────────────────────
sudo tee "$APP_DIR/state_engine.py" > /dev/null <<'PYEOF'
"""
Finite state machine for detecting unusual cash-register interactions.
Runs in a background thread consuming signals from the main camera loop and POS adapter.
"""

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, List, Optional, Tuple

log = logging.getLogger(__name__)


class State(Enum):
    IDLE                 = auto()
    DRAWER_OPEN          = auto()
    HAND_IN_CASH_ZONE    = auto()
    CASH_MOTION_DETECTED = auto()
    AWAITING_CONTEXT     = auto()
    UNUSUAL_EVENT        = auto()
    SUPPRESSED           = auto()


@dataclass
class EventRecord:
    event_id: str
    timestamp: float
    reason: str
    score: int
    timeline: List[Tuple[str, float]]
    pos_event: Optional[Any]
    clip_path: Optional[str] = None


class StateEngine:
    def __init__(self, config: dict, clip_buffer, emailer, storage, alert_queue, roi_manager) -> None:
        det = config.get("detection", {})
        self._alert_threshold = det.get("alert_threshold", 60)
        self._debounce_sec    = det.get("alert_debounce_sec", 120)
        self._max_per_hour    = det.get("max_alerts_per_hour", 10)
        self._context_window  = det.get("context_window_sec", 8)
        self._max_drawer_open = det.get("max_drawer_open_sec", 30)
        self._clip_pre        = det.get("clip_pre_seconds", 10)
        self._clip_post       = det.get("clip_post_seconds", 8)

        self._clip_buffer = clip_buffer
        self._emailer     = emailer
        self._storage     = storage
        self._alert_queue = alert_queue
        self._roi         = roi_manager

        self._state = State.IDLE
        self._score: int = 0
        self._timeline: List[Tuple[str, float]] = []
        self._event_id: Optional[str] = None
        self._event_reason: Optional[str] = None
        self._last_pos_event: Optional[Any] = None

        self._drawer_opened_at: Optional[float] = None
        self._drawer_open_score_given: bool = False
        self._hand_in_zone_frames: int = 0
        self._consecutive_drawer_frames: int = 0
        self._context_deadline: Optional[float] = None
        self._suppressed_at: Optional[float] = None
        self._last_sale_time: float = 0.0

        self._last_alert_time: float = 0.0
        self._alerts_this_hour: List[float] = []

        self._q: queue.Queue = queue.Queue()
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="state-engine")
        self._thread.start()
        log.info("StateEngine started")

    def stop(self) -> None:
        self._running = False
        self._q.put(None)
        if self._thread:
            self._thread.join(timeout=5)

    def update(self, tracks: list, detections: list, timestamp: float) -> None:
        self._q.put(("vision", tracks, detections, timestamp))

    def on_pos_event(self, pos_event: Any) -> None:
        self._q.put(("pos", pos_event))

    def _run(self) -> None:
        while self._running:
            try:
                item = self._q.get(timeout=0.5)
                if item is None:
                    break
                if item[0] == "vision":
                    _, tracks, detections, ts = item
                    self._process_vision(tracks, detections, ts)
                elif item[0] == "pos":
                    _, pos_event = item
                    self._process_pos(pos_event)
            except queue.Empty:
                self._check_timeouts(time.time())
            except Exception:
                log.exception("StateEngine unhandled exception")

    def _process_vision(self, tracks: list, detections: list, now: float) -> None:
        det_names = {d.class_name for d in detections}

        if self._state == State.IDLE:
            if "drawer_open" in det_names:
                self._consecutive_drawer_frames += 1
            else:
                self._consecutive_drawer_frames = 0
            if self._consecutive_drawer_frames >= 3:
                self._enter_drawer_open(now, score_bump=20)

        elif self._state == State.DRAWER_OPEN:
            if "drawer_closed" in det_names and "drawer_open" not in det_names:
                self._reset_to_idle(now); return

            hand_tracks = [t for t in tracks if t.class_name == "hand_in_zone"]
            if any(self._roi.in_zone(t.bbox, "cash_zone") for t in hand_tracks):
                self._hand_in_zone_frames += 1
                if self._hand_in_zone_frames >= 5:
                    self._add_signal("hand_in_cash_zone", now)
                    self._score += 20
                    self._state = State.HAND_IN_CASH_ZONE
                    self._hand_in_zone_frames = 0
                    log.info("-> HAND_IN_CASH_ZONE (score=%d)", self._score)
            else:
                self._hand_in_zone_frames = 0

            if (not self._drawer_open_score_given
                    and self._drawer_opened_at is not None
                    and now - self._drawer_opened_at > self._max_drawer_open
                    and now - self._last_sale_time > self._max_drawer_open):
                self._add_signal("drawer_held_open", now)
                self._score += 15
                self._event_reason = "drawer_held_open"
                self._drawer_open_score_given = True
                log.info("Drawer held open -> score=%d", self._score)

        elif self._state == State.HAND_IN_CASH_ZONE:
            cash_cls = {"bill_visible"}
            if any(d.class_name in cash_cls and self._roi.in_zone(d.bbox, "cash_zone") for d in detections):
                self._add_signal("cash_visible_in_zone", now)
                self._score += 25
                self._state = State.CASH_MOTION_DETECTED
                log.info("-> CASH_MOTION_DETECTED (score=%d)", self._score)
            elif not any(self._roi.in_zone(t.bbox, "cash_zone") for t in tracks if t.class_name == "hand_in_zone"):
                self._state = State.DRAWER_OPEN
                self._hand_in_zone_frames = 0

        elif self._state == State.CASH_MOTION_DETECTED:
            cash_zone_bbox = self._roi.get_bbox("cash_zone")
            for t in tracks:
                if self._roi.in_zone(t.bbox, "cash_zone"):
                    t.last_seen_zone = "cash_zone"
            if cash_zone_bbox:
                exit_tracks = [t for t in tracks
                               if t.class_name in ("hand_in_zone", "bill_visible")
                               and self._roi.is_exiting_zone(t, cash_zone_bbox, "cash_zone")]
                if exit_tracks:
                    self._add_signal("object_exiting_cash_zone", now)
                    self._score += 25
                    self._context_deadline = now + self._context_window
                    self._state = State.AWAITING_CONTEXT
                    log.info("-> AWAITING_CONTEXT (score=%d)", self._score)

    def _process_pos(self, pos_event: Any) -> None:
        now = time.time()
        etype = getattr(pos_event, "event_type", "")
        log.info("POS event: %s (state=%s)", etype, self._state.name)
        self._last_pos_event = pos_event

        if etype == "drawer_open" and self._state == State.IDLE:
            self._enter_drawer_open(now, score_bump=0)
        elif etype == "drawer_close":
            if self._state in (State.DRAWER_OPEN, State.SUPPRESSED, State.HAND_IN_CASH_ZONE):
                self._reset_to_idle(now)
        elif etype in ("sale_cash", "refund_cash"):
            self._last_sale_time = now
            if self._state in (State.DRAWER_OPEN, State.HAND_IN_CASH_ZONE,
                               State.CASH_MOTION_DETECTED, State.AWAITING_CONTEXT):
                self._state = State.SUPPRESSED
                self._suppressed_at = now
        elif etype == "no_sale" and self._state == State.AWAITING_CONTEXT:
            self._add_signal("pos_no_sale", now)
            self._score += 20
            self._event_reason = "no_sale_cash_motion"

    def _check_timeouts(self, now: float) -> None:
        if self._state == State.AWAITING_CONTEXT:
            if self._context_deadline and now >= self._context_deadline:
                if self._score >= self._alert_threshold:
                    self._emit_alert(now)
                else:
                    self._reset_to_idle(now)
        if self._state == State.SUPPRESSED:
            if self._suppressed_at and now - self._suppressed_at > 10:
                self._reset_to_idle(now)

    def _emit_alert(self, now: float) -> None:
        self._state = State.UNUSUAL_EVENT
        event_id   = self._event_id or str(uuid.uuid4())
        score      = self._score
        reason     = self._event_reason or "unusual_cash_activity"
        timeline   = list(self._timeline)
        pos_event  = self._last_pos_event
        clip_pre   = self._clip_pre
        clip_post  = self._clip_post
        can_alert  = self._can_send_alert(now)
        log.warning("UNUSUAL EVENT id=%s reason=%s score=%d", event_id, reason, score)
        clip_buffer = self._clip_buffer
        emailer = self._emailer
        storage = self._storage

        def _deferred():
            try:
                clip_path = clip_buffer.extract_clip(event_id, now, pre_seconds=clip_pre, post_seconds=clip_post)
                record = EventRecord(event_id=event_id, timestamp=now, reason=reason, score=score,
                                     timeline=timeline, pos_event=pos_event, clip_path=clip_path)
                storage.save_event(record)
                if can_alert:
                    emailer.send_alert(record)
            except Exception:
                log.exception("Deferred alert error for event %s", event_id)

        t = threading.Timer(clip_post, _deferred)
        t.daemon = True
        t.start()
        if can_alert:
            self._last_alert_time = now
            self._alerts_this_hour.append(now)
        self._reset_to_idle(now)

    def _can_send_alert(self, now: float) -> bool:
        if now - self._last_alert_time < self._debounce_sec:
            return False
        self._alerts_this_hour = [t for t in self._alerts_this_hour if now - t < 3600]
        return len(self._alerts_this_hour) < self._max_per_hour

    def _enter_drawer_open(self, now: float, score_bump: int) -> None:
        self._state = State.DRAWER_OPEN
        self._drawer_opened_at = now
        self._drawer_open_score_given = False
        self._hand_in_zone_frames = 0
        self._event_id = str(uuid.uuid4())
        if score_bump:
            self._score += score_bump
            self._add_signal("drawer_open_detected", now)
        log.info("-> DRAWER_OPEN (score=%d)", self._score)

    def _add_signal(self, name: str, timestamp: float) -> None:
        self._timeline.append((name, timestamp))

    def _reset_to_idle(self, now: float) -> None:
        self._state = State.IDLE
        self._score = 0
        self._timeline = []
        self._event_id = None
        self._event_reason = None
        self._last_pos_event = None
        self._drawer_opened_at = None
        self._drawer_open_score_given = False
        self._hand_in_zone_frames = 0
        self._consecutive_drawer_frames = 0
        self._context_deadline = None
        self._suppressed_at = None
PYEOF

# ── pos_adapter.py ────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/pos_adapter.py" > /dev/null <<'PYEOF'
"""
POS event ingestion — gpio, tcp, and mock backends.
"""

import json
import logging
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

log = logging.getLogger(__name__)


@dataclass
class POSEvent:
    event_id: str
    timestamp: float
    store_id: str
    register_id: str
    event_type: str
    transaction_id: str
    amount: float
    operator_id: str
    raw_payload: str


def _make_event(store_id, register_id, event_type, amount=0.0, operator_id="system",
                transaction_id="", raw="") -> POSEvent:
    return POSEvent(event_id=str(uuid.uuid4()), timestamp=time.time(),
                    store_id=store_id, register_id=register_id, event_type=event_type,
                    transaction_id=transaction_id or str(uuid.uuid4()),
                    amount=amount, operator_id=operator_id, raw_payload=raw)


class POSAdapter:
    def __init__(self, config: dict, event_callback: Callable) -> None:
        pos = config.get("pos", {})
        self._backend     = pos.get("backend", "mock")
        self._gpio_pin    = pos.get("gpio_pin", 17)
        self._tcp_host    = pos.get("tcp_host", "0.0.0.0")
        self._tcp_port    = pos.get("tcp_port", 9001)
        self._store_id    = pos.get("store_id", config.get("store_id", "STORE"))
        self._register_id = pos.get("register_id", config.get("register_id", "REG_01"))
        self._callback    = event_callback
        self._running     = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._running = True
        targets = {"gpio": self._run_gpio, "tcp": self._run_tcp, "mock": self._run_mock}
        target = targets.get(self._backend)
        if not target:
            raise ValueError(f"Unknown POS backend: {self._backend!r}")
        self._thread = threading.Thread(target=target, daemon=True, name=f"pos-{self._backend}")
        self._thread.start()
        log.info("POSAdapter started (backend=%s)", self._backend)

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def _run_gpio(self) -> None:
        try:
            import RPi.GPIO as GPIO
        except ImportError:
            log.error("RPi.GPIO not available")
            return
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(self._gpio_pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        last_state: Optional[int] = None
        def _edge(channel):
            nonlocal last_state
            time.sleep(0.2)
            val = GPIO.input(channel)
            if val == last_state:
                return
            last_state = val
            self._dispatch(_make_event(self._store_id, self._register_id,
                                       "drawer_open" if val == GPIO.LOW else "drawer_close"))
        GPIO.add_event_detect(self._gpio_pin, GPIO.BOTH, callback=_edge, bouncetime=200)
        try:
            while self._running:
                time.sleep(0.5)
        finally:
            GPIO.cleanup(self._gpio_pin)

    def _run_tcp(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._tcp_host, self._tcp_port))
        srv.listen(1)
        srv.settimeout(1.0)
        log.info("TCP POS listening on %s:%d", self._tcp_host, self._tcp_port)
        while self._running:
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            buf = ""
            conn.settimeout(1.0)
            try:
                while self._running:
                    try:
                        chunk = conn.recv(4096).decode("utf-8", errors="replace")
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        line = line.strip()
                        if line:
                            self._parse_tcp(line)
            finally:
                conn.close()
        srv.close()

    def _parse_tcp(self, line: str) -> None:
        try:
            p = json.loads(line)
            self._dispatch(POSEvent(
                event_id=p.get("event_id", str(uuid.uuid4())),
                timestamp=p.get("timestamp", time.time()),
                store_id=p.get("store_id", self._store_id),
                register_id=p.get("register_id", self._register_id),
                event_type=p.get("event_type", "unknown"),
                transaction_id=p.get("transaction_id", ""),
                amount=float(p.get("amount", 0)),
                operator_id=p.get("operator_id", ""),
                raw_payload=line,
            ))
        except (json.JSONDecodeError, ValueError):
            log.warning("Bad POS TCP message: %r", line[:200])

    _MOCK_SCRIPT = [
        ("drawer_open",  5),
        ("no_sale",      3),
        ("drawer_close", 2),
        ("drawer_open",  8),
        ("drawer_close", 42),
    ]

    def _run_mock(self) -> None:
        log.info("Mock POS backend started")
        while self._running:
            for etype, delay in self._MOCK_SCRIPT:
                if not self._running:
                    return
                self._dispatch(_make_event(self._store_id, self._register_id, etype))
                deadline = time.time() + delay
                while self._running and time.time() < deadline:
                    time.sleep(0.2)

    def _dispatch(self, evt: POSEvent) -> None:
        log.info("POS  type=%-15s  store=%s", evt.event_type, evt.store_id)
        try:
            self._callback(evt)
        except Exception:
            log.exception("POS callback error")
PYEOF

# ── clip_buffer.py ────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/clip_buffer.py" > /dev/null <<'PYEOF'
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
        fps            = config.get("camera_fps", 30)
        buf_sec        = det.get("ring_buffer_seconds", 30)
        self._clip_dir = Path(config.get("clip_dir", "/data/cashguard/clips"))
        self._max_clip_mb = config.get("storage", {}).get("max_clip_size_mb", 15)
        self._buf: deque = deque(maxlen=int(buf_sec * fps))
        self._lock = threading.Lock()
        self._fps  = fps
        log.info("ClipBuffer: %d frames (%.0fs @ %dfps)", int(buf_sec * fps), buf_sec, fps)

    def push(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.JPEG_QUALITY])
        if ok:
            with self._lock:
                self._buf.append((time.time(), buf.tobytes()))

    def extract_clip(self, event_id: str, event_time: float,
                     pre_seconds: float = 10.0, post_seconds: float = 8.0) -> Optional[str]:
        clip_start = event_time - pre_seconds
        clip_end   = event_time + post_seconds
        with self._lock:
            frames = [(ts, data) for ts, data in self._buf if clip_start <= ts <= clip_end]
        if not frames:
            log.warning("No frames in clip window for event %s", event_id)
            return None

        duration = frames[-1][0] - frames[0][0]
        date_str = time.strftime("%Y-%m-%d", time.localtime(event_time))
        out_dir  = self._clip_dir / date_str
        out_dir.mkdir(parents=True, exist_ok=True)

        tmp_avi = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as f:
                tmp_avi = f.name
            first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
            if first is None:
                return None
            h, w = first.shape[:2]
            writer = cv2.VideoWriter(tmp_avi, cv2.VideoWriter_fourcc(*"mp4v"), self._fps, (w, h))
            for _, data in frames:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    writer.write(img)
            writer.release()

            out_mp4 = str(out_dir / f"{event_id}.mp4")
            if not self._ffmpeg_encode(tmp_avi, out_mp4):
                return None
            size_mb = os.path.getsize(out_mp4) / 1_048_576
            log.info("Clip: %s  %.1f MB  %.1fs", out_mp4, size_mb, duration)
            return out_mp4
        except Exception:
            log.exception("Clip extraction failed")
            return None
        finally:
            if tmp_avi and os.path.exists(tmp_avi):
                os.unlink(tmp_avi)

    def _ffmpeg_encode(self, src: str, dst: str, crf: int = 23, scale: str = "") -> bool:
        cmd = ["ffmpeg", "-y", "-i", src]
        if scale:
            cmd += ["-vf", f"scale={scale}"]
        cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "fast",
                "-movflags", "+faststart", dst]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=120)
            if r.returncode != 0:
                log.error("ffmpeg: %s", r.stderr.decode(errors="replace")[-500:])
                return False
            return True
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            log.error("ffmpeg failed: %s", e)
            return False

    def compress_clip(self, path: str) -> str:
        if os.path.getsize(path) / 1_048_576 <= self._max_clip_mb:
            return path
        compressed = path.replace(".mp4", "_compressed.mp4")
        return compressed if self._ffmpeg_encode(path, compressed, crf=28, scale="854:480") else path
PYEOF

# ── emailer.py ────────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/emailer.py" > /dev/null <<'PYEOF'
"""
SMTP email alert sender. Credentials come exclusively from environment variables.
"""

import email.mime.base, email.mime.multipart, email.mime.text
import logging, os, smtplib, time
from email import encoders
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)
_RETRY_DELAYS = (30, 120, 300)


class Emailer:
    def __init__(self, config: dict) -> None:
        em = config.get("email", {})
        self._smtp_host    = em.get("smtp_host", "smtp.gmail.com")
        self._smtp_port    = int(em.get("smtp_port", 587))
        self._from_addr    = os.environ.get("CASHGUARD_SMTP_USER", "")
        self._password     = os.environ.get("CASHGUARD_SMTP_PASSWORD", "")
        self._to_addresses = em.get("to_addresses", [])
        self._store_id     = em.get("store_id", config.get("store_id", "STORE"))
        self._register_id  = em.get("register_id", config.get("register_id", "REG_01"))
        self._max_clip_mb  = config.get("storage", {}).get("max_clip_size_mb", 15)
        if not self._from_addr or not self._password:
            log.warning("SMTP credentials not set — email alerts disabled")

    def send_alert(self, event: Any) -> None:
        if not self._from_addr or not self._password:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(event.timestamp))
        subject = f"[CashGuard] Register Exception — Store {self._store_id} / Reg {self._register_id} — {ts}"
        timeline_lines = "\n".join(
            f"  {time.strftime('%H:%M:%S', time.localtime(t))}  {sig}"
            for sig, t in (event.timeline or []))
        pos_info = "No correlated POS event"
        if event.pos_event:
            pe = event.pos_event
            pos_info = (f"Event type : {pe.event_type}\n"
                        f"Transaction: {pe.transaction_id}\n"
                        f"Amount     : ${pe.amount:.2f}\n"
                        f"Operator   : {pe.operator_id}")
        body = (f"CashGuard Register Exception Report\n{'='*50}\n\n"
                f"Store      : {self._store_id}\nRegister   : {self._register_id}\n"
                f"Timestamp  : {ts}\nEvent ID   : {event.event_id}\n"
                f"Reason     : {event.reason}\nRisk Score : {event.score}\n\n"
                f"Signal Timeline\n---------------\n{timeline_lines or '  (none)'}\n\n"
                f"POS Correlation\n---------------\n{pos_info}\n\n"
                f"{'='*50}\nDISCLAIMER: Automated alert. No automated action taken.\n")
        self._send_with_retry(subject, body, getattr(event, "clip_path", None))

    def send_heartbeat(self, stats: Dict) -> None:
        if not self._from_addr or not self._password:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        subject = f"[CashGuard] Daily Health Summary — {self._store_id} — {ts}"
        body = (f"CashGuard Daily Health Summary\n{'='*40}\n\n"
                f"Uptime       : {stats.get('uptime_hours',0):.1f} hours\n"
                f"Alerts (24h) : {stats.get('alerts_24h',0)}\n"
                f"Avg FPS      : {stats.get('avg_fps',0):.1f}\n"
                f"Storage      : {stats.get('storage_used_gb',0):.2f} / {stats.get('storage_total_gb',0):.1f} GB\n"
                f"Camera       : {stats.get('camera_status','unknown')}\n"
                f"Model        : {stats.get('model_version','unknown')}\n")
        self._send_with_retry(subject, body, None)

    def _send_with_retry(self, subject: str, body: str, clip_path: Optional[str]) -> None:
        for attempt, delay in enumerate((*_RETRY_DELAYS, None), start=1):
            try:
                self._send(subject, body, clip_path)
                log.info("Email sent (attempt %d): %s", attempt, subject[:60])
                return
            except Exception as exc:
                if delay is None:
                    log.error("Email failed after %d attempts: %s", attempt, exc)
                    return
                log.warning("Email attempt %d failed (%s) — retry in %ds", attempt, exc, delay)
                time.sleep(delay)

    def _send(self, subject: str, body: str, clip_path: Optional[str]) -> None:
        import subprocess
        msg = email.mime.multipart.MIMEMultipart()
        msg["From"] = self._from_addr; msg["To"] = ", ".join(self._to_addresses)
        msg["Subject"] = subject
        msg.attach(email.mime.text.MIMEText(body, "plain"))
        if clip_path and Path(clip_path).exists():
            attach = clip_path
            size_mb = Path(attach).stat().st_size / 1_048_576
            if size_mb > self._max_clip_mb:
                compressed = clip_path.replace(".mp4", "_email.mp4")
                r = subprocess.run(
                    ["ffmpeg", "-y", "-i", clip_path, "-vf", "scale=854:480",
                     "-c:v", "libx264", "-crf", "28", "-preset", "fast", compressed],
                    capture_output=True, timeout=120)
                if r.returncode == 0:
                    attach = compressed
            part = email.mime.base.MIMEBase("video", "mp4")
            with open(attach, "rb") as fh:
                part.set_payload(fh.read())
            encoders.encode_base64(part)
            part.add_header("Content-Disposition", "attachment", filename=Path(attach).name)
            msg.attach(part)
        with smtplib.SMTP(self._smtp_host, self._smtp_port, timeout=30) as s:
            s.ehlo(); s.starttls(); s.ehlo()
            s.login(self._from_addr, self._password)
            s.sendmail(self._from_addr, self._to_addresses, msg.as_string())
PYEOF

# ── storage.py ────────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/storage.py" > /dev/null <<'PYEOF'
"""
SQLite-backed event persistence.
"""

import json, logging, os, sqlite3, time
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, timestamp REAL NOT NULL,
    store_id TEXT, register_id TEXT, reason TEXT, score INTEGER,
    state_timeline TEXT, pos_event_type TEXT, clip_path TEXT,
    review_status TEXT DEFAULT 'pending',
    reviewer_note TEXT, reviewed_at REAL,
    created_at REAL DEFAULT (unixepoch())
);
CREATE TABLE IF NOT EXISTS suppressed_events (
    event_id TEXT PRIMARY KEY, timestamp REAL NOT NULL,
    reason TEXT, pos_event_type TEXT, score INTEGER,
    created_at REAL DEFAULT (unixepoch())
);
CREATE TABLE IF NOT EXISTS health_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL NOT NULL,
    avg_fps REAL, alerts_count INTEGER, storage_used_gb REAL,
    camera_ok INTEGER, uptime_hours REAL
);
"""


class Storage:
    def __init__(self, config: dict) -> None:
        self._db_path     = config.get("db_path", "/data/cashguard/events.db")
        self._store_id    = config.get("store_id", "STORE")
        self._register_id = config.get("register_id", "REG_01")
        self._clip_dir    = Path(config.get("clip_dir", "/data/cashguard/clips"))
        self._retention   = config.get("storage", {}).get("retention_days", 30)
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as c:
            c.executescript(_DDL)
        log.info("Storage at %s", self._db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def save_event(self, event: Any) -> None:
        tl = json.dumps(event.timeline or [])
        pos_type = getattr(getattr(event, "pos_event", None), "event_type", None)
        with self._connect() as c:
            c.execute("""INSERT OR REPLACE INTO events
                (event_id,timestamp,store_id,register_id,reason,score,
                 state_timeline,pos_event_type,clip_path) VALUES (?,?,?,?,?,?,?,?,?)""",
                (event.event_id, event.timestamp, self._store_id, self._register_id,
                 event.reason, event.score, tl, pos_type, event.clip_path))

    def save_suppressed_event(self, event: Any, pos_event: Any) -> None:
        pos_type = getattr(pos_event, "event_type", None) if pos_event else None
        with self._connect() as c:
            c.execute("""INSERT OR REPLACE INTO suppressed_events
                (event_id,timestamp,reason,pos_event_type,score) VALUES (?,?,?,?,?)""",
                (event.event_id, event.timestamp, event.reason, pos_type, event.score))

    def get_pending_events(self) -> List[Dict]:
        with self._connect() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM events WHERE review_status='pending' ORDER BY timestamp DESC")]

    def get_event(self, event_id: str) -> Optional[Dict]:
        with self._connect() as c:
            r = c.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
        return dict(r) if r else None

    def get_all_events(self, limit: int = 100) -> List[Dict]:
        with self._connect() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (limit,))]

    def acknowledge_event(self, event_id: str, note: str, reviewer: str) -> None:
        with self._connect() as c:
            c.execute("""UPDATE events SET review_status='acknowledged',
                reviewer_note=?,reviewed_at=? WHERE event_id=?""",
                (f"[{reviewer}] {note}", time.time(), event_id))

    def dismiss_event(self, event_id: str, note: str, reviewer: str) -> None:
        with self._connect() as c:
            c.execute("""UPDATE events SET review_status='dismissed',
                reviewer_note=?,reviewed_at=? WHERE event_id=?""",
                (f"[{reviewer}] {note}", time.time(), event_id))

    def count_alerts_since(self, since_ts: float) -> int:
        with self._connect() as c:
            r = c.execute("SELECT COUNT(*) FROM events WHERE timestamp>=?", (since_ts,)).fetchone()
        return r[0] if r else 0

    def log_health(self, stats: Dict) -> None:
        with self._connect() as c:
            c.execute("""INSERT INTO health_log
                (timestamp,avg_fps,alerts_count,storage_used_gb,camera_ok,uptime_hours)
                VALUES (?,?,?,?,?,?)""",
                (time.time(), stats.get("avg_fps",0), stats.get("alerts_24h",0),
                 stats.get("storage_used_gb",0),
                 1 if stats.get("camera_status")=="ok" else 0, stats.get("uptime_hours",0)))

    def enforce_retention(self, days: Optional[int] = None) -> None:
        cutoff = time.time() - (days or self._retention) * 86_400
        with self._connect() as c:
            for row in c.execute("SELECT clip_path FROM events WHERE timestamp<? AND clip_path IS NOT NULL", (cutoff,)):
                clip = row[0]
                if clip and Path(clip).exists():
                    try:
                        os.unlink(clip)
                    except OSError:
                        pass
            c.execute("DELETE FROM events WHERE timestamp<?", (cutoff,))
            c.execute("DELETE FROM suppressed_events WHERE timestamp<?", (cutoff,))
            c.execute("DELETE FROM health_log WHERE timestamp<?", (cutoff,))
PYEOF

# ── health.py ─────────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/health.py" > /dev/null <<'PYEOF'
"""
System health monitor: watchdog, FPS, disk guard, daily heartbeat.
"""

import logging, os, shutil, socket, threading, time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import psutil

log = logging.getLogger(__name__)


def _sd_notify(message: str) -> None:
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
    FPS_WINDOW = 100
    NO_FRAME_TIMEOUT = 10.0
    CAMERA_FAIL_THRESHOLD = 3
    MIN_FREE_GB = 1.0
    TARGET_FREE_GB = 2.0

    def __init__(self, config: dict, emailer: Any, storage: Any) -> None:
        h = config.get("health", {})
        self._watchdog_interval = h.get("watchdog_interval_sec", 30)
        self._heartbeat_hour    = h.get("heartbeat_hour", 6)
        self._clip_dir          = Path(config.get("clip_dir", "/data/cashguard/clips"))
        self._model_version     = config.get("model_version", "unknown")
        self._emailer = emailer; self._storage = storage
        self._frame_times: deque = deque(maxlen=self.FPS_WINDOW)
        self._last_frame_time   = time.time()
        self._camera_fail_count = 0
        self._camera_ok         = True
        self._start_time        = time.time()
        self._last_heartbeat_day = -1
        self._running = False; self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="health")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def record_frame(self, ts: float) -> None:
        with self._lock:
            self._frame_times.append(ts)
            self._last_frame_time = ts
            self._camera_fail_count = 0
            self._camera_ok = True

    def _run(self) -> None:
        last_wd = last_cam = time.time()
        while self._running:
            time.sleep(1.0)
            now = time.time()
            if now - last_wd >= self._watchdog_interval:
                _sd_notify("WATCHDOG=1"); last_wd = now
            if now - last_cam >= 5.0:
                self._check_camera(now); last_cam = now
            if int(now) % 60 == 0:
                self._check_disk()
            lt = time.localtime(now)
            if lt.tm_hour == self._heartbeat_hour and lt.tm_yday != self._last_heartbeat_day:
                self._last_heartbeat_day = lt.tm_yday
                self._send_heartbeat()

    def _check_camera(self, now: float) -> None:
        with self._lock:
            last = self._last_frame_time
        if now - last > self.NO_FRAME_TIMEOUT:
            self._camera_fail_count += 1
            self._camera_ok = False
            log.error("Camera dead — no frames for %.0fs (fail #%d)", now - last, self._camera_fail_count)
            if self._camera_fail_count > self.CAMERA_FAIL_THRESHOLD:
                try:
                    self._emailer.send_heartbeat({**self.get_stats(), "camera_status": "FAILED"})
                except Exception:
                    log.exception("Camera-fail alert error")
                self._camera_fail_count = 0

    def _check_disk(self) -> None:
        try:
            usage = shutil.disk_usage(str(self._clip_dir))
            if usage.free / 1_073_741_824 < self.MIN_FREE_GB:
                log.warning("Low disk — cleaning old clips")
                for clip in sorted(self._clip_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime):
                    if shutil.disk_usage(str(self._clip_dir)).free / 1_073_741_824 >= self.TARGET_FREE_GB:
                        break
                    try:
                        clip.unlink()
                    except OSError:
                        pass
        except OSError:
            pass

    def _send_heartbeat(self) -> None:
        try:
            stats = self.get_stats()
            self._storage.log_health(stats)
            self._emailer.send_heartbeat(stats)
        except Exception:
            log.exception("Heartbeat error")

    def get_stats(self) -> dict:
        now = time.time()
        with self._lock:
            times = list(self._frame_times)
        span = times[-1] - times[0] if len(times) >= 2 else 0
        avg_fps = (len(times) - 1) / span if span > 0 else 0.0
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
        return {"uptime_hours": (now - self._start_time) / 3600, "avg_fps": round(avg_fps, 2),
                "alerts_24h": alerts_24h, "storage_used_gb": round(used_gb, 3),
                "storage_total_gb": round(total_gb, 1),
                "camera_status": "ok" if self._camera_ok else "failed",
                "model_version": self._model_version, "last_alert_time": "unknown"}
PYEOF

# ── app.py ────────────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/app.py" > /dev/null <<'PYEOF'
"""
CashGuard main entry point.
"""

import argparse, logging, os, queue, signal, sys, time
from pathlib import Path

import yaml

from clip_buffer  import ClipBuffer
from detector     import Detector
from emailer      import Emailer
from health       import HealthMonitor, _sd_notify
from pos_adapter  import POSAdapter
from roi_manager  import ROIManager
from state_engine import StateEngine
from storage      import Storage
from tracker      import Tracker


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def configure_logging(config: dict) -> None:
    log_path  = config.get("log_path", "/data/cashguard/logs/cashguard.log")
    log_level = os.environ.get("CASHGUARD_LOG_LEVEL", "INFO").upper()
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(log_path)]
    logging.basicConfig(level=getattr(logging, log_level, logging.INFO),
                        format="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
                        handlers=handlers, force=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CashGuard")
    parser.add_argument("--config", default="/opt/cashguard/config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    configure_logging(config)
    log = logging.getLogger("cashguard.main")
    log.info("CashGuard starting  config=%s", args.config)

    _stop = False
    def _handle(signum, frame):
        nonlocal _stop
        log.info("Signal %d — shutting down", signum)
        _stop = True
    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT,  _handle)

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

    pos_adapter.start(); health.start(); state_engine.start()

    cam_backend = config.get("camera_backend", "v4l2")
    cam_res     = config.get("camera_resolution", [1280, 720])
    cam_fps     = config.get("camera_fps", 30)
    cam_cfg     = config.get("camera", {})

    picam2 = None
    cap    = None

    if cam_backend == "v4l2":
        try:
            import cv2 as _cv2
            cam_device = config.get("camera_device", 0)
            cap = _cv2.VideoCapture(cam_device)
            cap.set(_cv2.CAP_PROP_FRAME_WIDTH,  cam_res[0])
            cap.set(_cv2.CAP_PROP_FRAME_HEIGHT, cam_res[1])
            cap.set(_cv2.CAP_PROP_FPS, cam_fps)
            cap.set(_cv2.CAP_PROP_FOURCC, _cv2.VideoWriter_fourcc(*"MJPG"))
            if not cap.isOpened():
                log.critical("Failed to open v4l2 camera device %s", cam_device)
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
            picam2.configure(picam2.create_video_configuration(
                main={"format": "RGB888", "size": (cam_res[0], cam_res[1])},
                controls={"FrameRate": cam_fps}))
            picam2.start()

            af_settle = cam_cfg.get("af_settle_seconds", 3)
            picam2.set_controls({"AfMode": libcamera_controls.AfModeEnum.Continuous})
            time.sleep(af_settle)
            picam2.set_controls({"AfMode": libcamera_controls.AfModeEnum.Manual})
        except Exception as exc:
            log.critical("Camera init failed: %s", exc)
            sys.exit(1)

        def _capture_frame():
            return picam2.capture_array()

    _sd_notify("READY=1")
    log.info("Camera (%s): %dx%d @ %d fps", cam_backend, cam_res[0], cam_res[1], cam_fps)

    stride = config.get("inference_stride", 2)
    wdi    = config.get("health", {}).get("watchdog_interval_sec", 30)
    fc = 0; last_wd = time.time()

    try:
        while not _stop:
            frame = _capture_frame()
            if frame is None:
                log.error("Camera read failed — skipping frame")
                continue
            now = time.time()
            clip_buffer.push(frame)
            health.record_frame(now)
            if fc % stride == 0:
                dets   = detector.detect(frame)
                tracks = tracker.update(dets, frame.shape)
                state_engine.update(tracks, dets, now)
            fc += 1
            if now - last_wd >= wdi:
                _sd_notify("WATCHDOG=1"); last_wd = now
    finally:
        _sd_notify("STOPPING=1")
        if picam2 is not None:
            picam2.stop()
        if cap is not None:
            cap.release()
        state_engine.stop(); pos_adapter.stop(); health.stop()
        log.info("CashGuard stopped")


if __name__ == "__main__":
    main()
PYEOF

# ── scripts/ ──────────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/scripts/test_camera.py" > /dev/null <<'PYEOF'
"""Standalone camera verification — python3 scripts/test_camera.py
Default backend is v4l2 (ELP-USB130W01MT-BFV). Use --backend picamera2 for CSI."""
import argparse, sys, time

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="v4l2", choices=["v4l2", "picamera2"])
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--fps", type=float, default=30.0)
    args = p.parse_args()
    cam_w, cam_h = (int(x) for x in args.res.lower().split("x"))

    print("CashGuard camera test\n" + "="*40)
    picam2 = None; cap = None; last_frame = None

    if args.backend == "v4l2":
        try:
            import cv2
        except ImportError as e:
            print(f"IMPORT ERROR: {e}\nCamera FAILED"); sys.exit(1)
        cap = cv2.VideoCapture(args.device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if not cap.isOpened():
            print(f"INIT ERROR: could not open v4l2 device {args.device}\nCamera FAILED"); sys.exit(1)

        def _capture():
            ret, bgr = cap.read()
            return bgr if ret else None
    else:
        try:
            from picamera2 import Picamera2
        except ImportError as e:
            print(f"IMPORT ERROR: {e}\nCamera FAILED"); sys.exit(1)
        try:
            picam2 = Picamera2()
            picam2.configure(picam2.create_video_configuration(
                main={"format": "RGB888", "size": (cam_w, cam_h)},
                controls={"FrameRate": args.fps}))
            picam2.start()
        except Exception as e:
            print(f"INIT ERROR: {e}\nCamera FAILED"); sys.exit(1)
        import cv2

        def _capture():
            return cv2.cvtColor(picam2.capture_array(), cv2.COLOR_RGB2BGR)

    print("Capturing 5 frames...")
    timestamps = []
    for i in range(5):
        frame = _capture()
        if frame is None:
            print(f"  Frame {i+1}: read failed"); continue
        timestamps.append(time.time())
        last_frame = frame
        h, w = frame.shape[:2]
        print(f"  Frame {i+1}: {w}x{h}")

    if picam2 is not None: picam2.stop()
    if cap is not None: cap.release()

    if len(timestamps) >= 2:
        elapsed = timestamps[-1] - timestamps[0]
        print(f"Measured FPS: {(len(timestamps)-1)/elapsed:.1f}" if elapsed > 0 else "FPS: n/a")

    if last_frame is not None:
        try:
            import cv2
            out = "/tmp/cashguard_test_frame.jpg"
            cv2.imwrite(out, last_frame)
            print(f"Test frame: {out}")
            print("Check focus/zoom on the ELP's manual varifocal lens against this frame.")
        except Exception as e:
            print(f"Could not save frame: {e}")
    else:
        print("\nNo frames captured — camera FAILED"); sys.exit(1)
    print("\nCamera OK")

if __name__ == "__main__":
    main()
PYEOF

sudo tee "$APP_DIR/scripts/calibrate_zones.py" > /dev/null <<'PYEOF'
"""Interactive zone calibration — python3 scripts/calibrate_zones.py"""
import json, sys
from pathlib import Path
import yaml

ZONES_PATH  = Path("/opt/cashguard/config/zones.json")
CONFIG_PATH = Path("/opt/cashguard/config/config.yaml")

def load_zones():
    with open(ZONES_PATH) as f: return json.load(f)

def save_zones(data):
    with open(ZONES_PATH, "w") as f: json.dump(data, f, indent=2)
    print(f"Saved to {ZONES_PATH}")

def draw_zones(frame, zones_data):
    import cv2
    COLOURS = {"person_zone":(200,200,0),"register_surface":(0,200,200),
                "cash_zone":(0,0,255),"exit_zone":(255,0,200)}
    h, w = frame.shape[:2]; out = frame.copy()
    for name, zone in zones_data.get("zones",{}).items():
        if not zone.get("enabled", True): continue
        x1,y1,x2,y2 = zone["bbox"]
        c = COLOURS.get(name,(180,180,180))
        cv2.rectangle(out,(int(x1*w),int(y1*h)),(int(x2*w),int(y2*h)),c,2)
        cv2.putText(out,name,(int(x1*w)+4,int(y1*h)+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,c,1)
    return out

def load_camera_config():
    if not CONFIG_PATH.exists(): return {}
    with open(CONFIG_PATH) as f: return yaml.safe_load(f) or {}

def capture_frame():
    import cv2
    config  = load_camera_config()
    backend = config.get("camera_backend", "v4l2")
    res     = config.get("camera_resolution", [1280, 720])

    if backend == "picamera2":
        from picamera2 import Picamera2
        p = Picamera2()
        p.configure(p.create_still_configuration(main={"format":"RGB888","size":tuple(res)}))
        p.start(); frame = p.capture_array(); p.stop()
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    device = config.get("camera_device", 0)
    cap = cv2.VideoCapture(device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, res[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open v4l2 device {device}")
    try:
        ret, frame = cap.read()
    finally:
        cap.release()
    if not ret:
        raise RuntimeError(f"Failed to read a frame from v4l2 device {device}")
    return frame

def parse_bbox(raw):
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4: raise ValueError("Need 4 values")
    x1,y1,x2,y2 = parts
    if not all(0<=v<=1 for v in parts): raise ValueError("Values must be 0.0-1.0")
    if x2<=x1 or y2<=y1: raise ValueError("x2>x1 and y2>y1 required")
    return parts

def main():
    import cv2
    if not ZONES_PATH.exists(): print(f"zones.json not found: {ZONES_PATH}"); sys.exit(1)
    data = load_zones()
    print("Current zones:")
    for n,z in data.get("zones",{}).items(): print(f"  {n:<20} {z['bbox']}")
    print("\nCapturing frame...")
    try: frame = capture_frame()
    except Exception as e: print(f"Camera error: {e}"); sys.exit(1)
    cv2.imshow("Current zones (press any key)", draw_zones(frame, data))
    cv2.waitKey(0); cv2.destroyAllWindows()
    updated = False
    for zone_name in list(data.get("zones",{}).keys()):
        current = data["zones"][zone_name]["bbox"]
        print(f"\nZone: {zone_name}  current: {current}")
        raw = input("  New bbox x1,y1,x2,y2 (Enter to keep): ").strip()
        if not raw: continue
        try: new_bbox = parse_bbox(raw)
        except ValueError as e: print(f"  Invalid ({e}) — skipped"); continue
        tmp = {**data, "zones": {**data["zones"], zone_name: {**data["zones"][zone_name],"bbox":new_bbox}}}
        cv2.imshow(f"Preview: {zone_name}", draw_zones(frame, tmp)); cv2.waitKey(1)
        if input("  Save? (y/n): ").strip().lower() == "y":
            data["zones"][zone_name]["bbox"] = new_bbox; updated = True; print("  Saved")
        cv2.destroyAllWindows()
    if updated: save_zones(data)
    else: print("No changes.")

if __name__ == "__main__": main()
PYEOF

sudo tee "$APP_DIR/scripts/download_model.sh" > /dev/null <<'SHEOF'
#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="/opt/cashguard/models"
PT_FILE="$MODEL_DIR/yolov8n.pt"
ONNX_FILE="$MODEL_DIR/yolov8n.onnx"
echo "CashGuard model download"; echo "========================="
mkdir -p "$MODEL_DIR"
if [ -f "$ONNX_FILE" ]; then echo "Already exists: $ONNX_FILE"; exit 0; fi
echo "Downloading yolov8n.pt..."
wget -q --show-progress -O "$PT_FILE" \
  "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
echo "Converting to ONNX..."
source /opt/cashguard/venv/bin/activate
yolo export model="$PT_FILE" format=onnx imgsz=640 opset=17 simplify=True
EXPORTED="${PT_FILE%.pt}.onnx"
[ -f "$EXPORTED" ] && [ "$EXPORTED" != "$ONNX_FILE" ] && mv "$EXPORTED" "$ONNX_FILE"
if [ -f "$ONNX_FILE" ]; then
  echo "Model ready: $ONNX_FILE ($(du -sh "$ONNX_FILE" | cut -f1))"
  echo "NOTE: COCO-pretrained for pipeline testing only."
else
  echo "ERROR: export failed"; exit 1
fi
rm -f "$PT_FILE"
SHEOF

# ── dashboard/ ────────────────────────────────────────────────────────────────
sudo tee "$APP_DIR/dashboard/server.py" > /dev/null <<'PYEOF'
"""Flask dashboard for reviewing CashGuard alerts."""
import json, logging, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from flask import Flask, abort, jsonify, redirect, render_template, request, send_file, url_for
import yaml

log = logging.getLogger(__name__)

def create_app(config: dict, storage) -> Flask:
    app = Flask(__name__, template_folder="templates")
    app.config["SECRET_KEY"] = os.environ.get("CASHGUARD_DASHBOARD_SECRET","dev-secret")
    clip_dir = Path(config.get("clip_dir", "/data/cashguard/clips"))

    @app.route("/")
    def index():
        events = storage.get_all_events(limit=200)
        for e in events:
            try: e["timeline_parsed"] = json.loads(e.get("state_timeline") or "[]")
            except: e["timeline_parsed"] = []
        return render_template("index.html", events=events)

    @app.route("/event/<event_id>")
    def event_detail(event_id):
        evt = storage.get_event(event_id)
        if evt is None: abort(404)
        try: evt["timeline_parsed"] = json.loads(evt.get("state_timeline") or "[]")
        except: evt["timeline_parsed"] = []
        return render_template("review.html", event=evt)

    @app.route("/event/<event_id>/acknowledge", methods=["POST"])
    def acknowledge(event_id):
        storage.acknowledge_event(event_id, request.form.get("note",""), request.form.get("reviewer","dashboard"))
        return redirect(url_for("event_detail", event_id=event_id))

    @app.route("/event/<event_id>/dismiss", methods=["POST"])
    def dismiss(event_id):
        storage.dismiss_event(event_id, request.form.get("note",""), request.form.get("reviewer","dashboard"))
        return redirect(url_for("event_detail", event_id=event_id))

    @app.route("/health")
    def health():
        import psutil, shutil, time
        try:
            u = shutil.disk_usage(str(clip_dir))
            return jsonify({"status":"ok","alerts_24h":storage.count_alerts_since(time.time()-86400),
                "storage_free_gb":round(u.free/1e9,2),"cpu_percent":psutil.cpu_percent(0.5),
                "mem_percent":psutil.virtual_memory().percent})
        except Exception as e:
            return jsonify({"status":"error","detail":str(e)}), 500

    @app.route("/clips/<path:filename>")
    def serve_clip(filename):
        requested = (clip_dir / filename).resolve()
        if not str(requested).startswith(str(clip_dir.resolve())): abort(403)
        if not requested.exists(): abort(404)
        return send_file(str(requested), mimetype="video/mp4")

    return app

def main():
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument("--config",default="/opt/cashguard/config/config.yaml")
    args = parser.parse_args()
    with open(args.config) as f: config = yaml.safe_load(f)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    from storage import Storage
    storage = Storage(config)
    d = config.get("dashboard",{})
    create_app(config, storage).run(host=d.get("host","0.0.0.0"), port=d.get("port",5000), debug=False)

if __name__ == "__main__": main()
PYEOF

sudo mkdir -p "$APP_DIR/dashboard/templates"

sudo tee "$APP_DIR/dashboard/templates/index.html" > /dev/null <<'HTMLEOF'
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="refresh" content="30">
  <title>CashGuard — Events</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css">
  <style>
    tr.pending{background:#fff9e6}tr.acknowledged{background:#eafaf1}
    tr.dismissed{background:#f1f1f1;color:#999}
    .score-hi{color:#dc3545;font-weight:700}.score-md{color:#fd7e14;font-weight:700}.score-lo{color:#999}
  </style>
</head>
<body>
<nav class="navbar navbar-dark bg-dark px-3 mb-4">
  <span class="navbar-brand fw-bold">&#128274; CashGuard</span>
  <span class="text-light small">Auto-refresh 30s</span>
  <a href="/health" class="btn btn-sm btn-outline-light">Health</a>
</nav>
<div class="container-fluid px-4">
  <h5 class="mb-3">Register Events <span class="badge bg-secondary">{{ events|length }}</span></h5>
  {% if not events %}<div class="alert alert-info">No events yet.</div>
  {% else %}
  <div class="table-responsive">
    <table class="table table-hover table-bordered align-middle">
      <thead class="table-dark"><tr><th>Time</th><th>Reason</th><th>Score</th><th>Status</th><th>Clip</th><th></th></tr></thead>
      <tbody>
      {% for e in events %}{% set st=e.review_status or 'pending' %}
      <tr class="{{ st }}">
        <td class="text-nowrap small">{{ e.timestamp }}</td>
        <td>{{ e.reason or '—' }}</td>
        <td>{% set s=e.score or 0 %}<span class="{{ 'score-hi' if s>=70 else ('score-md' if s>=50 else 'score-lo') }}">{{ s }}</span></td>
        <td><span class="badge bg-{{ 'warning text-dark' if st=='pending' else ('success' if st=='acknowledged' else 'secondary') }}">{{ st }}</span></td>
        <td>{% if e.clip_path %}<span class="text-success">&#10003;</span>{% else %}<span class="text-muted">—</span>{% endif %}</td>
        <td><a href="/event/{{ e.event_id }}" class="btn btn-sm btn-primary">Review</a></td>
      </tr>{% endfor %}
      </tbody>
    </table>
  </div>{% endif %}
</div>
</body></html>
HTMLEOF

sudo tee "$APP_DIR/dashboard/templates/review.html" > /dev/null <<'HTMLEOF'
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
  <title>CashGuard — Review</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css">
  <style>.timeline-item{border-left:3px solid #0d6efd;padding-left:12px;margin-bottom:8px}video{max-width:100%;background:#000;border-radius:6px}</style>
</head>
<body>
<nav class="navbar navbar-dark bg-dark px-3 mb-4">
  <span class="navbar-brand fw-bold">&#128274; CashGuard</span>
  <a href="/" class="btn btn-sm btn-outline-light">&larr; Back</a>
</nav>
<div class="container-fluid px-4">
<div class="row g-4">
  <div class="col-lg-6">
    <div class="card shadow-sm"><div class="card-header bg-dark text-white fw-bold">Clip</div>
    <div class="card-body text-center bg-black">
      {% if event.clip_path %}
      {% set fn = event.clip_path.split('/')[-2] + '/' + event.clip_path.split('/')[-1] %}
      <video controls autoplay muted><source src="/clips/{{ fn }}" type="video/mp4">No HTML5 video.</video>
      {% else %}<p class="text-muted py-5">No clip.</p>{% endif %}
    </div></div>
  </div>
  <div class="col-lg-6">
    <div class="card shadow-sm mb-3"><div class="card-header fw-bold">Details</div>
    <div class="card-body"><table class="table table-sm mb-0">
      <tr><th>Event ID</th><td><code class="small">{{ event.event_id }}</code></td></tr>
      <tr><th>Timestamp</th><td>{{ event.timestamp }}</td></tr>
      <tr><th>Reason</th><td><strong>{{ event.reason or '—' }}</strong></td></tr>
      <tr><th>Score</th><td><span class="badge fs-6 {{ 'bg-danger' if (event.score or 0)>=70 else ('bg-warning text-dark' if (event.score or 0)>=50 else 'bg-secondary') }}">{{ event.score or 0 }}</span></td></tr>
      <tr><th>Status</th><td>{{ event.review_status or 'pending' }}</td></tr>
      {% if event.reviewer_note %}<tr><th>Note</th><td>{{ event.reviewer_note }}</td></tr>{% endif %}
    </table></div></div>
    <div class="card shadow-sm mb-3"><div class="card-header fw-bold">Timeline</div>
    <div class="card-body">{% for sig,ts in (event.timeline_parsed or []) %}
      <div class="timeline-item"><span class="text-muted small">{{ ts }}</span><br><strong>{{ sig }}</strong></div>
    {% else %}<p class="text-muted">None.</p>{% endfor %}
    </div></div>
    <div class="card shadow-sm mb-3"><div class="card-header fw-bold">POS Correlation</div>
    <div class="card-body">
      {% if event.pos_event_type %}<p>Type: <strong>{{ event.pos_event_type }}</strong></p>
      {% else %}<p class="text-muted">No correlated POS event.</p>{% endif %}
    </div></div>
    {% if event.review_status == 'pending' %}
    <div class="card shadow-sm border-warning"><div class="card-header fw-bold bg-warning text-dark">Review</div>
    <div class="card-body">
      <textarea id="note" class="form-control mb-3" rows="2" placeholder="Optional note..."></textarea>
      <div class="d-flex gap-2">
        <form method="POST" action="/event/{{ event.event_id }}/acknowledge">
          <input type="hidden" name="reviewer" value="dashboard">
          <input type="hidden" name="note" id="note-ack">
          <button type="submit" class="btn btn-success" onclick="document.getElementById('note-ack').value=document.getElementById('note').value">&#10003; Acknowledge</button>
        </form>
        <form method="POST" action="/event/{{ event.event_id }}/dismiss">
          <input type="hidden" name="reviewer" value="dashboard">
          <input type="hidden" name="note" id="note-dis">
          <button type="submit" class="btn btn-secondary" onclick="document.getElementById('note-dis').value=document.getElementById('note').value">Dismiss</button>
        </form>
      </div>
    </div></div>
    {% else %}<div class="alert alert-secondary">Reviewed: <strong>{{ event.review_status }}</strong></div>{% endif %}
  </div>
</div></div>
</body></html>
HTMLEOF

ok "All source files written"

# =============================================================================
# STEP 3 — Configuration files
# =============================================================================
info "Step 3 — Writing configuration files"

sudo tee "$APP_DIR/config/config.yaml" > /dev/null <<'YAMLEOF'
store_id: "MEMCHIS_DAVIE"
register_id: "REG_01"
store_name: "Memchis"
timezone: "America/New_York"

log_path: "/data/cashguard/logs/cashguard.log"
db_path: "/data/cashguard/events.db"
clip_dir: "/data/cashguard/clips"
zones_path: "/opt/cashguard/config/zones.json"
model_path: "/opt/cashguard/models/yolov8n.onnx"
model_backend: "onnx"
model_version: "test-coco-pretrained"

camera_backend: "v4l2"      # v4l2 | picamera2
camera_device: 0            # device index for v4l2 (0 = /dev/video0, ELP-USB130W01MT-BFV)
camera_fps: 30
camera_resolution: [1280, 720]  # Native MJPG mode for the ELP-USB130W01MT-BFV at full 30 fps
camera:
  af_settle_seconds: 3      # picamera2 only — ELP lens is manual varifocal, no software AF

conf_threshold: 0.45
iou_threshold: 0.45
inference_stride: 2

detection:
  alert_threshold: 60
  alert_debounce_sec: 120
  max_alerts_per_hour: 10
  context_window_sec: 8
  max_drawer_open_sec: 30
  ring_buffer_seconds: 30
  clip_pre_seconds: 10
  clip_post_seconds: 8

pos:
  backend: "mock"
  gpio_pin: 17
  tcp_host: "0.0.0.0"
  tcp_port: 9001
  store_id: "MEMCHIS_DAVIE"
  register_id: "REG_01"

email:
  smtp_host: "smtp.gmail.com"
  smtp_port: 587
  from_address: "${CASHGUARD_SMTP_USER}"
  to_addresses:
    - "manager@example.com"
  store_id: "MEMCHIS_DAVIE"
  register_id: "REG_01"

storage:
  retention_days: 30
  max_clip_size_mb: 15
  min_free_space_gb: 1.0

health:
  watchdog_interval_sec: 30
  heartbeat_hour: 6

dashboard:
  enabled: true
  host: "0.0.0.0"
  port: 5000
  require_auth: false
YAMLEOF

sudo tee "$APP_DIR/config/zones.json" > /dev/null <<'JSONEOF'
{
  "version": "1.0",
  "register_id": "REG_01",
  "camera_resolution": [1280, 720],
  "zones": {
    "person_zone":      {"description":"Operator body area","bbox":[0.0,0.0,1.0,0.5],"enabled":true},
    "register_surface": {"description":"Counter and register","bbox":[0.05,0.45,0.95,0.75],"enabled":true},
    "cash_zone":        {"description":"Cash drawer interior","bbox":[0.15,0.70,0.75,1.0],"enabled":true},
    "exit_zone":        {"description":"Object exit area","bbox":[0.60,0.55,1.0,0.90],"enabled":true}
  },
  "notes": "Calibrate with scripts/calibrate_zones.py"
}
JSONEOF

sudo tee "$APP_DIR/config/.env.example" > /dev/null <<'ENVEOF'
# Copy to /etc/cashguard/.env and fill in real values
CASHGUARD_SMTP_USER=your-alerts-email@gmail.com
CASHGUARD_SMTP_PASSWORD=your_app_specific_password
CASHGUARD_DASHBOARD_SECRET=replace_with_random_64_char_string
CASHGUARD_LOG_LEVEL=INFO
ENVEOF

# /etc/cashguard/.env — create empty placeholder if not present
if [[ ! -f "$ENV_DIR/.env" ]]; then
  sudo cp "$APP_DIR/config/.env.example" "$ENV_DIR/.env"
  sudo chmod 600 "$ENV_DIR/.env"
  info "Created $ENV_DIR/.env (fill in credentials)"
fi

ok "Config files written"

# =============================================================================
# STEP 4 — systemd service
# =============================================================================
info "Step 4 — Installing systemd service"

sudo mkdir -p "$APP_DIR/systemd"
sudo tee "$APP_DIR/systemd/cashguard.service" > /dev/null <<'SVCEOF'
[Unit]
Description=CashGuard Cash Register Monitoring
After=network-online.target
Wants=network-online.target

[Service]
Type=notify
User=cashguard
Group=cashguard
WorkingDirectory=/opt/cashguard
EnvironmentFile=/etc/cashguard/.env
ExecStart=/opt/cashguard/venv/bin/python app.py --config /opt/cashguard/config/config.yaml
Restart=on-failure
RestartSec=10
StartLimitInterval=60
StartLimitBurst=3
WatchdogSec=60s
NotifyAccess=main
StandardOutput=journal
StandardError=journal
SyslogIdentifier=cashguard
PrivateTmp=true
NoNewPrivileges=true
ReadWritePaths=/data/cashguard /var/log

[Install]
WantedBy=multi-user.target
SVCEOF

ok "Service file written"

# =============================================================================
# STEP 1.5 — Python virtual environment and pip packages
# =============================================================================
info "Step 1.5 — Creating Python virtual environment"

if [[ ! -d "$APP_DIR/venv" ]]; then
  sudo python3 -m venv "$APP_DIR/venv"
  ok "venv created"
else
  info "venv already exists — skipping creation"
fi

# Use sudo -E to preserve CASHGUARD_* env vars if set
sudo "$APP_DIR/venv/bin/pip" install --quiet --upgrade pip wheel setuptools

# Install hailort Python bindings (best-effort)
sudo "$APP_DIR/venv/bin/pip" install --quiet hailort 2>/dev/null || \
  warn "hailort Python package not available — Hailo backend unavailable"

info "Installing Python packages (this may take a few minutes)..."
sudo "$APP_DIR/venv/bin/pip" install --quiet \
  "ultralytics==8.3.*" \
  "onnxruntime==1.19.*" \
  "opencv-python-headless==4.10.*" \
  "numpy==1.26.*" \
  scipy PyYAML lapx \
  "Flask==3.0.*" Jinja2 \
  requests python-dotenv watchdog psutil

ok "Python packages installed"

# =============================================================================
# STEP 1.6 — System user and permissions
# =============================================================================
info "Step 1.6 — Creating system user and setting permissions"

if ! id cashguard &>/dev/null; then
  sudo useradd -r -s /bin/false -d "$APP_DIR" cashguard
  ok "User 'cashguard' created"
else
  info "User 'cashguard' already exists"
fi

sudo usermod -aG video cashguard 2>/dev/null || true
sudo usermod -aG gpio  cashguard 2>/dev/null || true

sudo chown -R cashguard:cashguard "$APP_DIR"
sudo chown -R cashguard:cashguard "$DATA_DIR"
sudo chown -R cashguard:cashguard "$ENV_DIR"

# Scripts must be executable
sudo chmod +x "$APP_DIR/scripts/download_model.sh"
sudo chmod 755 "$APP_DIR/scripts/calibrate_zones.py"
sudo chmod 755 "$APP_DIR/scripts/test_camera.py"

ok "Permissions set"

# =============================================================================
# STEP 1.7 — Enable systemd service
# =============================================================================
info "Step 1.7 — Installing systemd service"

sudo cp "$APP_DIR/systemd/cashguard.service" /etc/systemd/system/cashguard.service
sudo systemctl daemon-reload
sudo systemctl enable cashguard
ok "cashguard.service enabled (not yet started)"

# =============================================================================
# STEP 5 — Verification checks
# =============================================================================
echo ""
echo "Running verification checks..."
echo "-----------------------------------------------------------------------"

PASS="${GRN}PASS${NC}"
FAIL="${RED}FAIL${NC}"
ALL_PASS=true

check() {
  local label="$1"
  local result="$2"
  printf "%-55s " "  [CHECK] $label"
  if [[ "$result" == "PASS" ]]; then
    echo -e "$PASS"
  else
    echo -e "$FAIL"
    ALL_PASS=false
  fi
}

check "Python venv exists" \
  "$([[ -f "$APP_DIR/venv/bin/python" ]] && echo PASS || echo FAIL)"

check "ultralytics installed" \
  "$("$APP_DIR/venv/bin/python" -c 'import ultralytics' 2>/dev/null && echo PASS || echo FAIL)"

check "onnxruntime installed" \
  "$("$APP_DIR/venv/bin/python" -c 'import onnxruntime' 2>/dev/null && echo PASS || echo FAIL)"

check "opencv-python-headless installed" \
  "$("$APP_DIR/venv/bin/python" -c 'import cv2' 2>/dev/null && echo PASS || echo FAIL)"

check "picamera2 available (optional — CSI cameras only, not the target hardware)" \
  "$(python3 -c 'import picamera2' 2>/dev/null && echo PASS || echo FAIL)"

check "ffmpeg available" \
  "$(command -v ffmpeg &>/dev/null && echo PASS || echo FAIL)"

check "sqlite3 available" \
  "$(command -v sqlite3 &>/dev/null && echo PASS || echo FAIL)"

check "config.yaml exists" \
  "$([[ -f "$APP_DIR/config/config.yaml" ]] && echo PASS || echo FAIL)"

check "zones.json exists" \
  "$([[ -f "$APP_DIR/config/zones.json" ]] && echo PASS || echo FAIL)"

check "/data/cashguard/clips directory exists" \
  "$([[ -d "$DATA_DIR/clips" ]] && echo PASS || echo FAIL)"

check "Camera detected (v4l2-ctl --list-devices)" \
  "$(v4l2-ctl --list-devices 2>/dev/null | grep -q "video" && echo PASS || echo FAIL)"

check "Hailo device detected (hailortcli scan)" \
  "$(command -v hailortcli &>/dev/null && hailortcli scan 2>/dev/null | grep -qi "hailo" && echo PASS || echo FAIL)"

check "systemd service file installed" \
  "$([[ -f /etc/systemd/system/cashguard.service ]] && echo PASS || echo FAIL)"

echo "-----------------------------------------------------------------------"

# =============================================================================
# Final summary
# =============================================================================
echo ""
echo -e "${GRN}================================================${NC}"
echo -e "${GRN}  CashGuard Setup Complete${NC}"
echo -e "${GRN}================================================${NC}"
echo ""
echo "Next steps:"
echo "  1. Fill in SMTP credentials:"
echo "     sudo nano /etc/cashguard/.env"
echo ""
echo "  2. Test the camera:"
echo "     python3 $APP_DIR/scripts/test_camera.py"
echo ""
echo "  3. Download the test model:"
echo "     bash $APP_DIR/scripts/download_model.sh"
echo ""
echo "  4. Calibrate zones for your camera position:"
echo "     python3 $APP_DIR/scripts/calibrate_zones.py"
echo ""
echo "  5. Start the service:"
echo "     sudo systemctl start cashguard"
echo "     sudo systemctl status cashguard"
echo ""
echo "  6. View the dashboard:"
DEVICE_IP=$(hostname -I | awk '{print $1}')
echo "     http://${DEVICE_IP}:5000"
echo ""
echo "  7. Watch live logs:"
echo "     journalctl -u cashguard -f"
echo ""
echo -e "${YLW}NOTE: The system currently uses a COCO-pretrained YOLOv8n model${NC}"
echo -e "${YLW}for pipeline testing. It will NOT reliably detect cash drawers,${NC}"
echo -e "${YLW}hands, or bills until you train and deploy the custom model with:${NC}"
echo "       drawer_open, drawer_closed, hand_in_zone,"
echo "       bill_visible, register_surface"
echo ""
echo -e "${YLW}POS backend is set to 'mock' mode (60s scripted cycle).${NC}"
echo -e "${YLW}Change pos.backend in config.yaml for real POS integration.${NC}"
echo ""
if $ALL_PASS; then
  echo -e "${GRN}All checks passed.${NC}"
else
  echo -e "${YLW}Some checks failed — see above. This is normal if Hailo is not${NC}"
  echo -e "${YLW}yet configured or the camera is not connected.${NC}"
fi
echo -e "${GRN}================================================${NC}"
