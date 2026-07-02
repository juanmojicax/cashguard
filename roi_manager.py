"""
Zone management: loads zones.json, tests bbox overlap, draws overlays.
Supports hot-reload when zones.json changes on disk.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

# BGR colours for zone overlays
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

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self._zones_path.exists():
            raise FileNotFoundError(f"zones.json not found: {self._zones_path}")
        try:
            with open(self._zones_path) as fh:
                data = json.load(fh)
            if "zones" not in data:
                raise ValueError("zones.json missing 'zones' key")
            self._zones = {
                name: z for name, z in data["zones"].items() if z.get("enabled", True)
            }
            self._mtime = self._zones_path.stat().st_mtime
            log.info("Loaded %d zones from %s", len(self._zones), self._zones_path)
        except (json.JSONDecodeError, KeyError) as exc:
            raise ValueError(f"Malformed zones.json: {exc}") from exc

    def _maybe_reload(self) -> None:
        try:
            mtime = self._zones_path.stat().st_mtime
            if mtime != self._mtime:
                log.info("zones.json changed — reloading")
                self._load()
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def in_zone(self, bbox_norm: Tuple[float, float, float, float], zone_name: str) -> bool:
        """Return True if bbox overlaps zone by more than OVERLAP_THRESHOLD."""
        self._maybe_reload()
        zone = self._zones.get(zone_name)
        if zone is None:
            return False
        zb = tuple(zone["bbox"])
        return self._iou(bbox_norm, zb) > self.OVERLAP_THRESHOLD

    def zone_center(self, zone_name: str) -> Optional[Tuple[float, float]]:
        self._maybe_reload()
        zone = self._zones.get(zone_name)
        if zone is None:
            return None
        b = zone["bbox"]
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)

    def get_bbox(self, zone_name: str) -> Optional[Tuple[float, float, float, float]]:
        self._maybe_reload()
        zone = self._zones.get(zone_name)
        if zone is None:
            return None
        return tuple(zone["bbox"])

    def zone_names(self) -> list:
        self._maybe_reload()
        return list(self._zones.keys())

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of frame with coloured zone rectangles overlaid."""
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

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0.0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)
