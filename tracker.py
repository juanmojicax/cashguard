"""
IoU-based multi-object tracker (ByteTrack-inspired, no external dependency).
Maintains stable track IDs across frames and computes per-track velocity.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from detector import Detection

log = logging.getLogger(__name__)

_next_id: int = 1


def _alloc_id() -> int:
    global _next_id
    tid = _next_id
    _next_id += 1
    return tid


def _center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _iou(a: Tuple, b: Tuple) -> float:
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


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]   # normalised x1,y1,x2,y2
    velocity: Tuple[float, float]              # (dx, dy) normalised per frame
    age: int                                   # frames matched at least once
    last_seen_zone: Optional[str]
    _prev_center: Tuple[float, float] = field(default=(0.0, 0.0), repr=False)
    _missed: int = field(default=0, repr=False)  # consecutive frames not matched


class Tracker:
    """Maintains a list of active tracks across frames."""

    MAX_MISSED: int = 15
    MIN_IOU: float = 0.30

    def __init__(self, config: dict) -> None:
        self._tracks: List[Track] = []
        log.info("Tracker initialised (max_missed=%d, min_iou=%.2f)", self.MAX_MISSED, self.MIN_IOU)

    # ------------------------------------------------------------------
    # Main update step
    # ------------------------------------------------------------------

    def update(
        self,
        detections: List[Detection],
        frame_shape: Tuple,
    ) -> List[Track]:
        """Match detections to existing tracks, create new ones, remove stale ones."""

        if not detections:
            for t in self._tracks:
                t._missed += 1
            self._tracks = [t for t in self._tracks if t._missed <= self.MAX_MISSED]
            return list(self._tracks)

        n_tracks = len(self._tracks)
        n_dets = len(detections)

        # Build IoU matrix — only match same-class objects
        iou_matrix = np.zeros((n_tracks, n_dets), dtype=np.float32)
        for ti, track in enumerate(self._tracks):
            for di, det in enumerate(detections):
                if track.class_name == det.class_name:
                    iou_matrix[ti, di] = _iou(track.bbox, det.bbox)

        matched_tracks: set = set()
        matched_dets: set = set()

        # Greedy matching: repeatedly pick the best IoU pair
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

        # Increment miss counter for unmatched tracks
        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track._missed += 1

        # Spawn new tracks for unmatched detections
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

    # ------------------------------------------------------------------
    # Zone exit detection
    # ------------------------------------------------------------------

    def is_exiting_zone(
        self,
        track: Track,
        zone_bbox: Tuple[float, float, float, float],
        zone_name: str,
    ) -> bool:
        """Return True when a track that was inside zone_name has moved outside it
        and its velocity vector points away from the zone centre."""
        if track.last_seen_zone != zone_name:
            return False
        cx, cy = _center(track.bbox)
        zx1, zy1, zx2, zy2 = zone_bbox
        # Still inside — not exiting
        if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
            return False
        # Velocity points away from zone centre?
        zone_cx = (zx1 + zx2) / 2.0
        zone_cy = (zy1 + zy2) / 2.0
        dx, dy = track.velocity
        # Dot product of velocity with (track→zone_centre) vector; negative = moving away
        dot = dx * (zone_cx - cx) + dy * (zone_cy - cy)
        return dot < 0.0

    def get_track(self, track_id: int) -> Optional[Track]:
        for t in self._tracks:
            if t.track_id == track_id:
                return t
        return None
