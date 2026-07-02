"""
POS event ingestion layer.
Supports three backends: gpio, tcp, and mock (for testing).
All backends call the same event_callback on a background thread.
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
    event_type: str           # drawer_open | drawer_close | sale_cash | refund_cash | no_sale
    transaction_id: str
    amount: float
    operator_id: str
    raw_payload: str


def _make_event(store_id: str, register_id: str, event_type: str,
                amount: float = 0.0, operator_id: str = "system",
                transaction_id: str = "", raw: str = "") -> POSEvent:
    return POSEvent(
        event_id=str(uuid.uuid4()),
        timestamp=time.time(),
        store_id=store_id,
        register_id=register_id,
        event_type=event_type,
        transaction_id=transaction_id or str(uuid.uuid4()),
        amount=amount,
        operator_id=operator_id,
        raw_payload=raw,
    )


class POSAdapter:
    def __init__(self, config: dict, event_callback: Callable[[POSEvent], None]) -> None:
        pos_cfg = config.get("pos", {})
        self._backend     = pos_cfg.get("backend", "mock")
        self._gpio_pin    = pos_cfg.get("gpio_pin", 17)
        self._tcp_host    = pos_cfg.get("tcp_host", "0.0.0.0")
        self._tcp_port    = pos_cfg.get("tcp_port", 9001)
        self._store_id    = pos_cfg.get("store_id", config.get("store_id", "STORE"))
        self._register_id = pos_cfg.get("register_id", config.get("register_id", "REG_01"))
        self._callback    = event_callback
        self._running     = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._running = True
        if self._backend == "gpio":
            self._thread = threading.Thread(target=self._run_gpio, daemon=True, name="pos-gpio")
        elif self._backend == "tcp":
            self._thread = threading.Thread(target=self._run_tcp, daemon=True, name="pos-tcp")
        elif self._backend == "mock":
            self._thread = threading.Thread(target=self._run_mock, daemon=True, name="pos-mock")
        else:
            raise ValueError(f"Unknown POS backend: {self._backend!r}")
        self._thread.start()
        log.info("POSAdapter started (backend=%s)", self._backend)

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        log.info("POSAdapter stopped")

    # ------------------------------------------------------------------
    # GPIO backend — drawer open/close via a single pin
    # ------------------------------------------------------------------

    def _run_gpio(self) -> None:
        try:
            import RPi.GPIO as GPIO
        except ImportError:
            log.error("RPi.GPIO not available — GPIO POS backend cannot start")
            return

        GPIO.setmode(GPIO.BCM)
        GPIO.setup(self._gpio_pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)

        last_state: Optional[int] = None

        def _edge(channel: int) -> None:
            nonlocal last_state
            time.sleep(0.2)  # 200 ms debounce
            val = GPIO.input(channel)
            if val == last_state:
                return
            last_state = val
            etype = "drawer_open" if val == GPIO.LOW else "drawer_close"
            evt = _make_event(self._store_id, self._register_id, etype)
            self._dispatch(evt)

        GPIO.add_event_detect(self._gpio_pin, GPIO.BOTH, callback=_edge, bouncetime=200)
        log.info("GPIO POS backend listening on BCM pin %d", self._gpio_pin)

        try:
            while self._running:
                time.sleep(0.5)
        finally:
            GPIO.cleanup(self._gpio_pin)

    # ------------------------------------------------------------------
    # TCP backend — newline-delimited JSON stream
    # ------------------------------------------------------------------

    def _run_tcp(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._tcp_host, self._tcp_port))
        srv.listen(1)
        srv.settimeout(1.0)
        log.info("TCP POS backend listening on %s:%d", self._tcp_host, self._tcp_port)

        while self._running:
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            log.info("POS TCP client connected from %s", addr)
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
                            self._parse_tcp_line(line)
            except Exception:
                log.exception("TCP POS read error")
            finally:
                conn.close()

        srv.close()

    def _parse_tcp_line(self, line: str) -> None:
        try:
            payload = json.loads(line)
            evt = POSEvent(
                event_id=payload.get("event_id", str(uuid.uuid4())),
                timestamp=payload.get("timestamp", time.time()),
                store_id=payload.get("store_id", self._store_id),
                register_id=payload.get("register_id", self._register_id),
                event_type=payload.get("event_type", "unknown"),
                transaction_id=payload.get("transaction_id", ""),
                amount=float(payload.get("amount", 0.0)),
                operator_id=payload.get("operator_id", ""),
                raw_payload=line,
            )
            self._dispatch(evt)
        except (json.JSONDecodeError, KeyError, ValueError):
            log.warning("Malformed POS TCP message: %r", line[:200])

    # ------------------------------------------------------------------
    # Mock backend — scripted sequence for testing
    # ------------------------------------------------------------------

    # Sequence: drawer_open → (5s) → no_sale → (3s) → drawer_close → (2s) → repeat
    _MOCK_SCRIPT = [
        ("drawer_open",  5),
        ("no_sale",      3),
        ("drawer_close", 2),
        ("drawer_open",  8),
        # Second open with no transaction → will trigger hold-open score
        ("drawer_close", 42),  # fill remainder to 60 s cycle
    ]

    def _run_mock(self) -> None:
        log.info("Mock POS backend started (60 s cycle)")
        while self._running:
            for etype, delay in self._MOCK_SCRIPT:
                if not self._running:
                    return
                evt = _make_event(self._store_id, self._register_id, etype)
                self._dispatch(evt)
                # Sleep in small increments so stop() is responsive
                deadline = time.time() + delay
                while self._running and time.time() < deadline:
                    time.sleep(0.2)

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _dispatch(self, evt: POSEvent) -> None:
        log.info("POS event  type=%-15s  store=%s  reg=%s",
                 evt.event_type, evt.store_id, evt.register_id)
        try:
            self._callback(evt)
        except Exception:
            log.exception("POS callback raised an exception")
