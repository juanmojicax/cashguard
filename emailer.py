"""
SMTP email alert sender with retry logic and optional clip attachment.
Credentials are read exclusively from environment variables.
"""

import email.mime.base
import email.mime.multipart
import email.mime.text
import logging
import os
import smtplib
import time
from email import encoders
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

_RETRY_DELAYS = (30, 120, 300)   # seconds between retries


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
            log.warning(
                "CASHGUARD_SMTP_USER or CASHGUARD_SMTP_PASSWORD not set — "
                "email alerts will be disabled"
            )

    # ------------------------------------------------------------------
    # Alert email
    # ------------------------------------------------------------------

    def send_alert(self, event: Any) -> None:
        if not self._from_addr or not self._password:
            log.warning("Email not configured — skipping alert for event %s", event.event_id)
            return

        ts_str    = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(event.timestamp))
        subject   = (
            f"[CashGuard] Register Exception — "
            f"Store {self._store_id} / Reg {self._register_id} — {ts_str}"
        )

        timeline_lines = "\n".join(
            f"  {time.strftime('%H:%M:%S', time.localtime(t))}  {sig}"
            for sig, t in (event.timeline or [])
        )

        pos_info = "No correlated POS event"
        if event.pos_event:
            pe = event.pos_event
            pos_info = (
                f"Event type : {pe.event_type}\n"
                f"Transaction: {pe.transaction_id}\n"
                f"Amount     : ${pe.amount:.2f}\n"
                f"Operator   : {pe.operator_id}"
            )

        body = (
            f"CashGuard Register Exception Report\n"
            f"{'=' * 50}\n\n"
            f"Store      : {self._store_id}\n"
            f"Register   : {self._register_id}\n"
            f"Timestamp  : {ts_str}\n"
            f"Event ID   : {event.event_id}\n"
            f"Reason     : {event.reason}\n"
            f"Risk Score : {event.score}\n\n"
            f"Signal Timeline\n"
            f"---------------\n"
            f"{timeline_lines or '  (none)'}\n\n"
            f"POS Correlation\n"
            f"---------------\n"
            f"{pos_info}\n\n"
            f"{'=' * 50}\n"
            f"DISCLAIMER: This is an automated detection alert.\n"
            f"No automated action has been taken. Please review\n"
            f"the attached clip and use your judgement.\n"
        )

        clip_path = getattr(event, "clip_path", None)
        self._send_with_retry(subject, body, clip_path)

    # ------------------------------------------------------------------
    # Heartbeat email
    # ------------------------------------------------------------------

    def send_heartbeat(self, stats: Dict) -> None:
        if not self._from_addr or not self._password:
            return

        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
        subject = f"[CashGuard] Daily Health Summary — {self._store_id} — {ts_str}"

        body = (
            f"CashGuard Daily Health Summary\n"
            f"{'=' * 40}\n\n"
            f"Uptime          : {stats.get('uptime_hours', 0):.1f} hours\n"
            f"Alerts (24h)    : {stats.get('alerts_24h', 0)}\n"
            f"Avg FPS         : {stats.get('avg_fps', 0):.1f}\n"
            f"Storage used    : {stats.get('storage_used_gb', 0):.2f} GB "
            f"/ {stats.get('storage_total_gb', 0):.1f} GB\n"
            f"Camera status   : {stats.get('camera_status', 'unknown')}\n"
            f"Model version   : {stats.get('model_version', 'unknown')}\n"
            f"Last alert      : {stats.get('last_alert_time', 'never')}\n"
        )
        self._send_with_retry(subject, body, None)

    # ------------------------------------------------------------------
    # Internal: build and send with retry
    # ------------------------------------------------------------------

    def _send_with_retry(self, subject: str, body: str, clip_path: Optional[str]) -> None:
        for attempt, delay in enumerate((*_RETRY_DELAYS, None), start=1):
            try:
                self._send(subject, body, clip_path)
                log.info("Email sent: %s (attempt %d)", subject[:60], attempt)
                return
            except Exception as exc:
                if delay is None:
                    log.error("Email failed after %d attempts: %s", attempt, exc)
                    return
                log.warning("Email attempt %d failed (%s) — retry in %ds", attempt, exc, delay)
                time.sleep(delay)

    def _send(self, subject: str, body: str, clip_path: Optional[str]) -> None:
        msg = email.mime.multipart.MIMEMultipart()
        msg["From"]    = self._from_addr
        msg["To"]      = ", ".join(self._to_addresses)
        msg["Subject"] = subject
        msg.attach(email.mime.text.MIMEText(body, "plain"))

        if clip_path and Path(clip_path).exists():
            attach_path = self._maybe_compress(clip_path)
            with open(attach_path, "rb") as fh:
                part = email.mime.base.MIMEBase("video", "mp4")
                part.set_payload(fh.read())
            encoders.encode_base64(part)
            part.add_header(
                "Content-Disposition",
                "attachment",
                filename=Path(attach_path).name,
            )
            msg.attach(part)

        with smtplib.SMTP(self._smtp_host, self._smtp_port, timeout=30) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(self._from_addr, self._password)
            server.sendmail(self._from_addr, self._to_addresses, msg.as_string())

    def _maybe_compress(self, clip_path: str) -> str:
        """Compress clip to 480p if it exceeds max_clip_size_mb."""
        import subprocess
        size_mb = Path(clip_path).stat().st_size / 1_048_576
        if size_mb <= self._max_clip_mb:
            return clip_path
        log.info("Clip %.1f MB > limit %.0f MB — compressing for email", size_mb, self._max_clip_mb)
        compressed = clip_path.replace(".mp4", "_email.mp4")
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", clip_path,
             "-vf", "scale=854:480", "-c:v", "libx264", "-crf", "28",
             "-preset", "fast", compressed],
            capture_output=True, timeout=120,
        )
        if result.returncode == 0 and Path(compressed).exists():
            return compressed
        log.warning("Compression failed — attaching original")
        return clip_path
