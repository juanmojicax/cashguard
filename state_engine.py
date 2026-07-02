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


# ---------------------------------------------------------------------------
# State enumeration
# ---------------------------------------------------------------------------

class State(Enum):
    IDLE                 = auto()
    DRAWER_OPEN          = auto()
    HAND_IN_CASH_ZONE    = auto()
    CASH_MOTION_DETECTED = auto()
    AWAITING_CONTEXT     = auto()
    UNUSUAL_EVENT        = auto()
    SUPPRESSED           = auto()


# ---------------------------------------------------------------------------
# Event record
# ---------------------------------------------------------------------------

@dataclass
class EventRecord:
    event_id: str
    timestamp: float
    reason: str
    score: int
    timeline: List[Tuple[str, float]]
    pos_event: Optional[Any]
    clip_path: Optional[str] = None


# ---------------------------------------------------------------------------
# State engine
# ---------------------------------------------------------------------------

class StateEngine:
    def __init__(self, config: dict, clip_buffer, emailer, storage, alert_queue, roi_manager) -> None:
        det = config.get("detection", {})
        self._alert_threshold   = det.get("alert_threshold", 60)
        self._debounce_sec      = det.get("alert_debounce_sec", 120)
        self._max_per_hour      = det.get("max_alerts_per_hour", 10)
        self._context_window    = det.get("context_window_sec", 8)
        self._max_drawer_open   = det.get("max_drawer_open_sec", 30)
        self._clip_pre          = det.get("clip_pre_seconds", 10)
        self._clip_post         = det.get("clip_post_seconds", 8)

        self._clip_buffer  = clip_buffer
        self._emailer      = emailer
        self._storage      = storage
        self._alert_queue  = alert_queue
        self._roi          = roi_manager

        # --- FSM state ---
        self._state = State.IDLE
        self._score: int = 0
        self._timeline: List[Tuple[str, float]] = []
        self._event_id: Optional[str] = None
        self._event_reason: Optional[str] = None
        self._last_pos_event: Optional[Any] = None

        # --- Counters / timestamps ---
        self._drawer_opened_at: Optional[float] = None
        self._drawer_open_score_given: bool = False
        self._hand_in_zone_frames: int = 0
        self._consecutive_drawer_frames: int = 0
        self._context_deadline: Optional[float] = None
        self._suppressed_at: Optional[float] = None
        self._last_sale_time: float = 0.0

        # --- Alert rate limiting ---
        self._last_alert_time: float = 0.0
        self._alerts_this_hour: List[float] = []

        # --- Background thread ---
        self._q: queue.Queue = queue.Queue()
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="state-engine")
        self._thread.start()
        log.info("StateEngine started in state %s", self._state.name)

    def stop(self) -> None:
        self._running = False
        self._q.put(None)
        if self._thread:
            self._thread.join(timeout=5)
        log.info("StateEngine stopped")

    # -----------------------------------------------------------------------
    # Public signal ingestion (called from external threads)
    # -----------------------------------------------------------------------

    def update(self, tracks: list, detections: list, timestamp: float) -> None:
        self._q.put(("vision", tracks, detections, timestamp))

    def on_pos_event(self, pos_event: Any) -> None:
        self._q.put(("pos", pos_event))

    # -----------------------------------------------------------------------
    # Background processing loop
    # -----------------------------------------------------------------------

    def _run(self) -> None:
        while self._running:
            try:
                item = self._q.get(timeout=0.5)
                if item is None:
                    break
                kind = item[0]
                if kind == "vision":
                    _, tracks, detections, ts = item
                    self._process_vision(tracks, detections, ts)
                elif kind == "pos":
                    _, pos_event = item
                    self._process_pos(pos_event)
            except queue.Empty:
                self._check_timeouts(time.time())
            except Exception:
                log.exception("StateEngine unhandled exception")

    # -----------------------------------------------------------------------
    # Vision signal processing
    # -----------------------------------------------------------------------

    def _process_vision(self, tracks: list, detections: list, now: float) -> None:
        det_names = {d.class_name for d in detections}

        # ---- IDLE ----
        if self._state == State.IDLE:
            if "drawer_open" in det_names:
                self._consecutive_drawer_frames += 1
            else:
                self._consecutive_drawer_frames = 0

            if self._consecutive_drawer_frames >= 3:
                score_bump = 20
                self._enter_drawer_open(now, score_bump)

        # ---- DRAWER_OPEN ----
        elif self._state == State.DRAWER_OPEN:
            if "drawer_closed" in det_names and "drawer_open" not in det_names:
                log.info("Vision: drawer closed → IDLE")
                self._reset_to_idle(now)
                return

            # Check hand-in-zone
            hand_tracks = [t for t in tracks if t.class_name == "hand_in_zone"]
            hand_in_cash = any(self._roi.in_zone(t.bbox, "cash_zone") for t in hand_tracks)

            if hand_in_cash:
                self._hand_in_zone_frames += 1
                if self._hand_in_zone_frames >= 5:
                    self._add_signal("hand_in_cash_zone", now)
                    self._score += 20
                    self._state = State.HAND_IN_CASH_ZONE
                    self._hand_in_zone_frames = 0
                    log.info("→ HAND_IN_CASH_ZONE (score=%d)", self._score)
            else:
                self._hand_in_zone_frames = 0

            # Drawer held open > max_drawer_open_sec with no sale
            if (
                not self._drawer_open_score_given
                and self._drawer_opened_at is not None
                and now - self._drawer_opened_at > self._max_drawer_open
                and now - self._last_sale_time > self._max_drawer_open
            ):
                self._add_signal("drawer_held_open", now)
                self._score += 15
                self._event_reason = "drawer_held_open"
                self._drawer_open_score_given = True
                log.info("Drawer held open too long → score=%d", self._score)

        # ---- HAND_IN_CASH_ZONE ----
        elif self._state == State.HAND_IN_CASH_ZONE:
            cash_cls = {"bill_visible", "coin_visible"}
            cash_in_zone = any(
                d.class_name in cash_cls and self._roi.in_zone(d.bbox, "cash_zone")
                for d in detections
            )
            hand_tracks = [t for t in tracks if t.class_name == "hand_in_zone"]
            hand_in_cash = any(self._roi.in_zone(t.bbox, "cash_zone") for t in hand_tracks)

            if cash_in_zone:
                self._add_signal("cash_visible_in_zone", now)
                self._score += 25
                self._state = State.CASH_MOTION_DETECTED
                log.info("→ CASH_MOTION_DETECTED (score=%d)", self._score)
            elif not hand_in_cash:
                # Hand left zone with no cash class observed
                log.info("Hand left cash zone — no cash class → DRAWER_OPEN")
                self._state = State.DRAWER_OPEN
                self._hand_in_zone_frames = 0

        # ---- CASH_MOTION_DETECTED ----
        elif self._state == State.CASH_MOTION_DETECTED:
            cash_zone_bbox = self._roi.get_bbox("cash_zone")
            exit_tracks = []
            if cash_zone_bbox:
                for t in tracks:
                    if t.class_name in ("hand_in_zone", "bill_visible", "coin_visible"):
                        if self._roi.is_exiting_zone(t, cash_zone_bbox, "cash_zone"):  # type: ignore[arg-type]
                            exit_tracks.append(t)

            # Update last_seen_zone for tracks inside cash_zone
            for t in tracks:
                if self._roi.in_zone(t.bbox, "cash_zone"):
                    t.last_seen_zone = "cash_zone"

            if exit_tracks:
                self._add_signal("object_exiting_cash_zone", now)
                self._score += 25
                self._context_deadline = now + self._context_window
                self._state = State.AWAITING_CONTEXT
                log.info("→ AWAITING_CONTEXT (score=%d, deadline=+%.0fs)", self._score, self._context_window)

        # ---- AWAITING_CONTEXT — timeout handled by _check_timeouts ----
        elif self._state == State.AWAITING_CONTEXT:
            pass

        # ---- SUPPRESSED — timeout handled by _check_timeouts ----
        elif self._state == State.SUPPRESSED:
            if "drawer_closed" in det_names:
                log.info("Drawer closed during SUPPRESSED → IDLE")
                self._reset_to_idle(now)

    # -----------------------------------------------------------------------
    # POS signal processing
    # -----------------------------------------------------------------------

    def _process_pos(self, pos_event: Any) -> None:
        now = time.time()
        etype = getattr(pos_event, "event_type", "")
        log.info("POS event: %s (state=%s)", etype, self._state.name)
        self._last_pos_event = pos_event

        if etype == "drawer_open":
            if self._state == State.IDLE:
                self._enter_drawer_open(now, score_bump=0)

        elif etype == "drawer_close":
            if self._state in (State.DRAWER_OPEN, State.SUPPRESSED, State.HAND_IN_CASH_ZONE):
                log.info("POS drawer_close → IDLE")
                self._reset_to_idle(now)

        elif etype in ("sale_cash", "refund_cash"):
            self._last_sale_time = now
            if self._state in (State.DRAWER_OPEN, State.HAND_IN_CASH_ZONE,
                                State.CASH_MOTION_DETECTED, State.AWAITING_CONTEXT):
                log.info("POS %s → SUPPRESSED", etype)
                self._state = State.SUPPRESSED
                self._suppressed_at = now

        elif etype == "no_sale":
            if self._state == State.AWAITING_CONTEXT:
                self._add_signal("pos_no_sale", now)
                self._score += 20
                self._event_reason = "no_sale_cash_motion"
                log.info("POS no_sale during AWAITING_CONTEXT → score=%d", self._score)
                # Deadline may already trigger alert via _check_timeouts

    # -----------------------------------------------------------------------
    # Periodic timeout checks (called from loop on queue.Empty)
    # -----------------------------------------------------------------------

    def _check_timeouts(self, now: float) -> None:
        if self._state == State.AWAITING_CONTEXT:
            if self._context_deadline and now >= self._context_deadline:
                log.info("Context deadline expired (score=%d, threshold=%d)",
                         self._score, self._alert_threshold)
                if self._score >= self._alert_threshold:
                    self._emit_alert(now)
                else:
                    log.info("Score below threshold — resetting to IDLE")
                    self._reset_to_idle(now)

        if self._state == State.SUPPRESSED:
            if self._suppressed_at and now - self._suppressed_at > 10:
                log.info("SUPPRESSED timeout → IDLE")
                self._reset_to_idle(now)

    # -----------------------------------------------------------------------
    # Alert emission
    # -----------------------------------------------------------------------

    def _emit_alert(self, now: float) -> None:
        self._state = State.UNUSUAL_EVENT
        event_id     = self._event_id or str(uuid.uuid4())
        event_time   = now
        score        = self._score
        reason       = self._event_reason or "unusual_cash_activity"
        timeline     = list(self._timeline)
        pos_event    = self._last_pos_event
        clip_pre     = self._clip_pre
        clip_post    = self._clip_post

        log.warning("UNUSUAL EVENT id=%s reason=%s score=%d", event_id, reason, score)

        clip_buffer  = self._clip_buffer
        emailer      = self._emailer
        storage      = self._storage

        can_alert = self._can_send_alert(now)

        def _deferred():
            try:
                clip_path = clip_buffer.extract_clip(event_id, event_time,
                                                     pre_seconds=clip_pre,
                                                     post_seconds=clip_post)
                record = EventRecord(
                    event_id=event_id,
                    timestamp=event_time,
                    reason=reason,
                    score=score,
                    timeline=timeline,
                    pos_event=pos_event,
                    clip_path=clip_path,
                )
                storage.save_event(record)
                if can_alert:
                    emailer.send_alert(record)
            except Exception:
                log.exception("Error in deferred alert for event %s", event_id)

        # Wait clip_post seconds so the buffer captures post-event footage
        t = threading.Timer(clip_post, _deferred)
        t.daemon = True
        t.start()

        if can_alert:
            self._last_alert_time = now
            self._alerts_this_hour.append(now)

        self._reset_to_idle(now)

    def _can_send_alert(self, now: float) -> bool:
        if now - self._last_alert_time < self._debounce_sec:
            log.info("Alert debounced (%ds cooldown)", self._debounce_sec)
            return False
        self._alerts_this_hour = [t for t in self._alerts_this_hour if now - t < 3600]
        if len(self._alerts_this_hour) >= self._max_per_hour:
            log.warning("Alert circuit breaker: %d/hr limit reached", self._max_per_hour)
            return False
        return True

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _enter_drawer_open(self, now: float, score_bump: int) -> None:
        self._state = State.DRAWER_OPEN
        self._drawer_opened_at = now
        self._drawer_open_score_given = False
        self._hand_in_zone_frames = 0
        self._event_id = str(uuid.uuid4())
        if score_bump:
            self._score += score_bump
            self._add_signal("drawer_open_detected", now)
        log.info("→ DRAWER_OPEN (score=%d)", self._score)

    def _add_signal(self, name: str, timestamp: float) -> None:
        self._timeline.append((name, timestamp))
        log.debug("Signal: %s  state=%s  score=%d", name, self._state.name, self._score)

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
        log.debug("→ IDLE")
