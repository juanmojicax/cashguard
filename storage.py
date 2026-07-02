"""
SQLite-backed event persistence.
Handles events, suppressed events, health log, retention, and review workflow.
"""

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS events (
    event_id        TEXT PRIMARY KEY,
    timestamp       REAL NOT NULL,
    store_id        TEXT,
    register_id     TEXT,
    reason          TEXT,
    score           INTEGER,
    state_timeline  TEXT,
    pos_event_type  TEXT,
    clip_path       TEXT,
    review_status   TEXT DEFAULT 'pending',
    reviewer_note   TEXT,
    reviewed_at     REAL,
    created_at      REAL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS suppressed_events (
    event_id        TEXT PRIMARY KEY,
    timestamp       REAL NOT NULL,
    reason          TEXT,
    pos_event_type  TEXT,
    score           INTEGER,
    created_at      REAL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS health_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       REAL NOT NULL,
    avg_fps         REAL,
    alerts_count    INTEGER,
    storage_used_gb REAL,
    camera_ok       INTEGER,
    uptime_hours    REAL
);
"""


class Storage:
    def __init__(self, config: dict) -> None:
        self._db_path    = config.get("db_path", "/data/cashguard/events.db")
        self._store_id   = config.get("store_id", "STORE")
        self._register_id = config.get("register_id", "REG_01")
        self._retention  = config.get("storage", {}).get("retention_days", 30)
        self._clip_dir   = Path(config.get("clip_dir", "/data/cashguard/clips"))

        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        log.info("Storage initialised at %s", self._db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_DDL)

    # ------------------------------------------------------------------
    # Event persistence
    # ------------------------------------------------------------------

    def save_event(self, event: Any) -> None:
        timeline_json = json.dumps(event.timeline or [])
        pos_type = None
        if event.pos_event:
            pos_type = getattr(event.pos_event, "event_type", None)

        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO events
                   (event_id, timestamp, store_id, register_id, reason, score,
                    state_timeline, pos_event_type, clip_path)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (event.event_id, event.timestamp, self._store_id, self._register_id,
                 event.reason, event.score, timeline_json, pos_type, event.clip_path),
            )
        log.debug("Saved event %s  reason=%s  score=%d", event.event_id, event.reason, event.score)

    def save_suppressed_event(self, event: Any, pos_event: Any) -> None:
        pos_type = getattr(pos_event, "event_type", None) if pos_event else None
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO suppressed_events
                   (event_id, timestamp, reason, pos_event_type, score)
                   VALUES (?,?,?,?,?)""",
                (event.event_id, event.timestamp, event.reason, pos_type, event.score),
            )

    # ------------------------------------------------------------------
    # Review workflow
    # ------------------------------------------------------------------

    def get_pending_events(self) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE review_status='pending' ORDER BY timestamp DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_event(self, event_id: str) -> Optional[Dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM events WHERE event_id=?", (event_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_all_events(self, limit: int = 100) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def acknowledge_event(self, event_id: str, note: str, reviewer: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE events
                   SET review_status='acknowledged', reviewer_note=?, reviewed_at=?
                   WHERE event_id=?""",
                (f"[{reviewer}] {note}", time.time(), event_id),
            )

    def dismiss_event(self, event_id: str, note: str, reviewer: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE events
                   SET review_status='dismissed', reviewer_note=?, reviewed_at=?
                   WHERE event_id=?""",
                (f"[{reviewer}] {note}", time.time(), event_id),
            )

    def count_alerts_since(self, since_ts: float) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM events WHERE timestamp >= ?", (since_ts,)
            ).fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------
    # Health logging
    # ------------------------------------------------------------------

    def log_health(self, stats: Dict) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO health_log
                   (timestamp, avg_fps, alerts_count, storage_used_gb, camera_ok, uptime_hours)
                   VALUES (?,?,?,?,?,?)""",
                (
                    time.time(),
                    stats.get("avg_fps", 0.0),
                    stats.get("alerts_24h", 0),
                    stats.get("storage_used_gb", 0.0),
                    1 if stats.get("camera_status") == "ok" else 0,
                    stats.get("uptime_hours", 0.0),
                ),
            )

    # ------------------------------------------------------------------
    # Retention enforcement
    # ------------------------------------------------------------------

    def enforce_retention(self, days: Optional[int] = None) -> None:
        cutoff = time.time() - (days or self._retention) * 86_400
        with self._connect() as conn:
            old_clips = conn.execute(
                "SELECT clip_path FROM events WHERE timestamp < ? AND clip_path IS NOT NULL",
                (cutoff,),
            ).fetchall()
            for row in old_clips:
                clip = row[0]
                if clip and Path(clip).exists():
                    try:
                        os.unlink(clip)
                        log.info("Retention: deleted clip %s", clip)
                    except OSError as exc:
                        log.warning("Could not delete clip %s: %s", clip, exc)

            conn.execute("DELETE FROM events WHERE timestamp < ?", (cutoff,))
            conn.execute("DELETE FROM suppressed_events WHERE timestamp < ?", (cutoff,))
            conn.execute("DELETE FROM health_log WHERE timestamp < ?", (cutoff,))
        log.info("Retention sweep complete (cutoff=%s)", time.strftime("%Y-%m-%d", time.localtime(cutoff)))
