# CashGuard — CLAUDE.md

## What this project is

CashGuard is a cash-register activity monitoring system for a Raspberry Pi 5 with the Hailo-8 AI HAT+. It uses YOLOv8 object detection to watch the cash drawer and operator hands, runs a finite state machine to score suspicious interactions, and sends SMTP email alerts with H.264 video clips when the risk score exceeds a threshold.

**Target hardware:** Raspberry Pi 5 (8 GB) + Hailo-8 AI HAT+ (26 TOPS) + ELP-USB130W01MT-BFV USB camera (1.3MP AR0130 sensor, 2.8-12mm manual varifocal lens)  
**Target OS:** Raspberry Pi OS Lite 64-bit Bookworm  
**Camera mount:** mounted above/on the register screen (screen-top mount), close range ~1-2 ft from the counter, facing the operator and angled down to frame the operator, the counter top, and the drawer (see [Camera mounting position](#camera-mounting-position--training-constraint))

---

## Repository layout

```
cashguard-basic/
├── setup_cashguard.sh          # Single-file Pi installer (idempotent)
├── requirements.txt            # pip dependencies
│
├── app.py                      # Entry point — wires all components, runs camera loop
├── detector.py                 # YOLOv8 ONNX/Hailo inference + NMS
├── tracker.py                  # IoU-based multi-object tracker + velocity + zone-exit
├── state_engine.py             # 7-state FSM + score system + alert emission
├── pos_adapter.py              # POS event ingestion: gpio | tcp | mock
├── clip_buffer.py              # Thread-safe ring buffer + ffmpeg H.264 extractor
├── emailer.py                  # SMTP alert + daily heartbeat (STARTTLS, retry)
├── storage.py                  # SQLite: events, suppressed, health_log, retention
├── roi_manager.py              # Zone IoU tests, hot-reload on file change
├── health.py                   # Watchdog, FPS tracker, disk guard, daily heartbeat
│
├── config/
│   ├── config.yaml             # All runtime config — never hardcode in .py files
│   ├── zones.json              # Normalized zone bboxes — edit via calibrate_zones.py
│   └── .env.example            # Secrets template → copy to /etc/cashguard/.env
│
├── scripts/
│   ├── collect_frames.py       # [Pi] Live camera capture for training data
│   ├── split_dataset.py        # [PC] Split labeled images into train/val
│   ├── deploy_model.sh         # [GPU machine] Export ONNX → SCP → restart Pi service
│   ├── download_model.sh       # [Pi] Download COCO YOLOv8n for pipeline testing only
│   ├── calibrate_zones.py      # [Pi] Interactive zone editor with live preview
│   └── test_camera.py          # [Pi] Camera smoke test (standalone)
│
├── training/
│   ├── data.yaml               # YOLO dataset config — set path: before training
│   ├── classes.txt             # Class list in index order (for LabelImg)
│   ├── train.py                # YOLOv8 fine-tuning script (GPU machine)
│   └── evaluate.py             # Per-class mAP/recall with production thresholds
│
├── dashboard/
│   ├── server.py               # Flask review UI
│   └── templates/
│       ├── index.html          # Event list, auto-refresh 30 s, Bootstrap 5
│       └── review.html         # Event detail, video player, acknowledge/dismiss form
│
└── systemd/
    └── cashguard.service       # Type=notify, WatchdogSec=60s, EnvironmentFile
```

Dataset directory (created locally during training, not committed):
```
dataset/
├── images/train/  images/val/
└── labels/train/  labels/val/
```

---

## Runtime paths (on the Pi)

| Path | Purpose |
|---|---|
| `/opt/cashguard/` | Application root (owned by `cashguard` user) |
| `/opt/cashguard/venv/` | Python virtualenv |
| `/opt/cashguard/models/<name>.onnx` | Active model — path set in config.yaml |
| `/opt/cashguard/config/config.yaml` | Runtime config |
| `/opt/cashguard/config/zones.json` | Zone definitions (hot-reload on change) |
| `/etc/cashguard/.env` | Secrets — loaded by systemd, never in config.yaml |
| `/data/cashguard/clips/YYYY-MM-DD/` | H.264 video clips |
| `/data/cashguard/events.db` | SQLite database |
| `/data/cashguard/logs/cashguard.log` | Application log |

---

## Component wiring (app.py)

```
camera (v4l2 | picamera2) ──► ClipBuffer  (ring buffer — main thread pushes JPEG frames)
                  │
                  ▼  every inference_stride frames
              Detector ──► Tracker ──► StateEngine.update()  ◄── POSAdapter.on_pos_event()
                                            │  (queue.Queue — never blocks camera loop)
                                            ▼  on alert
                              threading.Timer(clip_post_seconds)
                                            │
                                            ▼
                              ClipBuffer.extract_clip() ──► Emailer ──► Storage
```

- Camera loop and `ClipBuffer.push()` run on the **main thread**.
- `StateEngine`, `POSAdapter`, `HealthMonitor` each run on their own **daemon threads**.
- `StateEngine` consumes from a `queue.Queue`; the main loop never waits on it.
- `ClipBuffer` is guarded by `threading.Lock` — push and extract are concurrent-safe.
- Alert emission schedules a `threading.Timer(clip_post_seconds, fn)` so the buffer captures post-event footage before the clip is extracted.

---

## State machine (state_engine.py)

States (enum `State`):
```
IDLE → DRAWER_OPEN → HAND_IN_CASH_ZONE → CASH_MOTION_DETECTED → AWAITING_CONTEXT
                                                                        │
                                                                  UNUSUAL_EVENT
                                                                  SUPPRESSED
```

Score signals and points:
| Signal | Points | Trigger |
|---|---|---|
| Vision drawer_open (3 consecutive frames) | +20 | IDLE → DRAWER_OPEN |
| hand_in_zone in cash_zone (5+ frames) | +20 | DRAWER_OPEN → HAND_IN_CASH_ZONE |
| bill visible in cash_zone | +25 | HAND_IN_CASH_ZONE → CASH_MOTION_DETECTED |
| object exiting cash_zone | +25 | CASH_MOTION_DETECTED → AWAITING_CONTEXT |
| drawer held open > 30 s, no sale | +15 | score bump in DRAWER_OPEN |
| POS `no_sale` in AWAITING_CONTEXT | +20 | score bump |

- Alert fires when `score >= alert_threshold` (default **60**) after context deadline expires.
- Debounce: 120 s between alerts. Circuit breaker: max 10 alerts/hour.
- POS `sale_cash` or `refund_cash` in any active state → SUPPRESSED (clears after 10 s or drawer_close).

---

## Detection classes

Class index order is a contract between the model and the code. Do not change it.

```python
CLASS_NAMES = [
    "drawer_open",      # 0
    "drawer_closed",    # 1
    "hand_in_zone",     # 2
    "bill_visible",     # 3
    "register_surface", # 4
]
```

Coins are **not tracked** — this is a deliberate scope decision (bills only), not a placeholder. Do not re-add a `coin_visible` class without updating this contract, `training/data.yaml`, `training/classes.txt`, and every embedded copy of `CLASS_NAMES` in `setup_cashguard.sh`.

The test model (`yolov8n.onnx`) is COCO-pretrained (80 classes). Class IDs are mapped with `cid % 5` — detections are meaningless for production use. Replace with the custom-trained model.

---

## Configuration

**Never hardcode values in `.py` files.** All tuning lives in `config/config.yaml`.  
**Never put secrets in `config.yaml`.** `CASHGUARD_SMTP_USER` and `CASHGUARD_SMTP_PASSWORD` come exclusively from environment variables, loaded by systemd from `/etc/cashguard/.env`.

Key knobs:

```yaml
inference_stride: 2           # Run detector every Nth frame (2 = 15 fps inferences at 30 fps camera)
conf_threshold: 0.45          # Detection confidence cutoff
iou_threshold: 0.45           # NMS IoU threshold

camera_backend: "v4l2"          # v4l2 (USB — ELP-USB130W01MT-BFV) | picamera2 (CSI, not the target hardware)
camera_device: 0                # v4l2 device index (0 = /dev/video0)
camera_resolution: [1280, 720]  # Native MJPG mode for the ELP at full 30 fps (also does
                                 #   1280x960@15fps or 640x480@30fps)
camera_fps: 30

detection:
  alert_threshold: 60         # Score required to emit alert
  alert_debounce_sec: 120     # Minimum seconds between alerts
  max_alerts_per_hour: 10     # Circuit breaker
  context_window_sec: 8       # Seconds to wait for POS confirm after cash motion
  max_drawer_open_sec: 30     # Seconds before held-open score triggers
  ring_buffer_seconds: 30     # Frame ring buffer size
  clip_pre_seconds: 10        # Clip starts N seconds before the event
  clip_post_seconds: 8        # Clip ends N seconds after the event

pos:
  backend: "mock"             # mock | gpio | tcp
```

---

## Zones (zones.json)

Bboxes are **normalized** `[x1, y1, x2, y2]` in `[0.0, 1.0]` coordinates.

`ROIManager` hot-reloads when the file modification time changes — no restart needed after calibration.  
Overlap test threshold: IoU > 0.30 (`ROIManager.OVERLAP_THRESHOLD`).

Calibrate:
```bash
python3 /opt/cashguard/scripts/calibrate_zones.py
```

---

## POS backends

| Backend | How it works |
|---|---|
| `mock` | 60 s scripted cycle: `drawer_open → no_sale → drawer_close → drawer_open → drawer_close` |
| `gpio` | BCM pin 17, `LOW=drawer_open` / `HIGH=drawer_close`, 200 ms debounce via RPi.GPIO |
| `tcp` | Newline-delimited JSON on `tcp_host:tcp_port`; fields map directly to `POSEvent` dataclass |

---

## Model backends

| Backend | Status |
|---|---|
| `onnx` | Fully implemented via `onnxruntime` (CPU, ~7–10 fps on Pi 5) |
| `hailo` | Fully implemented via `hailo_platform` SDK (NPU, 30+ fps) |

Switch backends by changing `model_backend` in `config.yaml` and pointing `model_path` at the matching file:

```yaml
# CPU path (testing)
model_backend: "onnx"
model_path: "/opt/cashguard/models/cashguard_v1.onnx"

# NPU path (production)
model_backend: "hailo"
model_path: "/opt/cashguard/models/cashguard_v1.hef"
```

Hailo initialisation (`_init_hailo`) uses `VDevice` + `create_infer_model()`. Inference (`_detect_hailo`) handles two output shapes automatically:
- `[nc+4, 8400]` — raw YOLOv8 head (no SDK post-processing compiled in) → routed through `_parse_yolov8_output`
- `[N, 6]` — SDK-decoded boxes `[x1, y1, x2, y2, conf, class_id]` → routed through `_parse_decoded_output`

Which shape appears depends on the `hailo_model_zoo` compilation flags used in `deploy_model.sh`.

---

## Dashboard

Flask app at `http://<pi-ip>:5000`. Run standalone:
```bash
/opt/cashguard/venv/bin/python /opt/cashguard/dashboard/server.py
```

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Event list (pending/acknowledged/dismissed) |
| `/event/<id>` | GET | Detail: video player, timeline, POS info |
| `/event/<id>/acknowledge` | POST | Mark acknowledged with reviewer note |
| `/event/<id>/dismiss` | POST | Mark dismissed |
| `/health` | GET | JSON system stats (CPU, disk, alerts 24h) |
| `/clips/<path>` | GET | Serve clip file (path-traversal protected) |

---

## Custom model training

Training happens on a GPU machine. Inference runs on the Pi. The ONNX model is the hand-off artifact.

```
Pi (collect_frames.py)
    → label machine (LabelImg / Roboflow / CVAT)
        → GPU machine (train.py → best.pt)
            → deploy_model.sh (ONNX → Pi → systemctl restart)
```

### Camera mounting position — training constraint

**The camera must be at its production position before collecting any frames.** All training images must come from the same fixed mount as production or the model will not generalise.

Fixed position: **mounted above/on the register screen (screen-top mount), close range ~1-2 ft (30-60 cm) from the counter**, facing the operator across the counter and angled slightly down so the operator, the counter top, and the drawer are all in frame. This is a close-up shot, not a wide overview — the register's own screen sits behind the camera and is generally out of frame, which is fine: `POSAdapter`, not vision, is the source of truth for register/screen state. The ELP-USB130W01MT-BFV's 2.8-12mm lens is manual varifocal (no software autofocus) — set it to the wide end and adjust focus by hand at mount time using `scripts/test_camera.py` to check the saved frame; it is never touched again after that.

Frame layout (approximate — depends on exact mount height/angle; confirm against a live preview frame before a full capture session):
```
TOP    ── operator head, shoulders, upper torso  ← person_zone
MIDDLE ── operator hands/arms reaching across the counter, counter top  ← register_surface
BOTTOM ── drawer tray interior when open, nearest the camera  ← cash_zone
```

At this close range, `bill_visible` and `hand_in_zone` occupy far more pixels than a distant ceiling mount would give — `camera_resolution` (1280x720, see Configuration below) has plenty of headroom against the Step 5 thresholds. Coins are not tracked (see Detection classes above), which also removes the hardest small-object class from the model's job.

### Step 1 — Collect frames on the Pi

```bash
python3 scripts/collect_frames.py --note "morning_bills_operator_A"
# SPACE=capture  Z=toggle zones  Q=quit
# Output: ~/cashguard_frames/<timestamp>_<note>/frame_NNNNNN.jpg
```

Vary across sessions: drawer at 25/50/100% open, both hands, all bill denominations ($1–$100 flat and crumpled), empty and full drawer, morning/midday/evening lighting, multiple operators.

Transfer to labeling machine:
```bash
scp -r pi@<pi-ip>:~/cashguard_frames ./dataset/raw/
```

### Step 2 — Label (YOLO format)

```bash
pip install labelImg
labelImg ./dataset/raw/<session>  ./training/classes.txt
# Set format to YOLO in LabelImg before drawing boxes
```

Each image gets a `.txt` sidecar: one line per object → `<class_id> <cx> <cy> <w> <h>` (normalized).

**Annotation rules for the screen-top mount angle:**
| Class | Rule |
|---|---|
| `drawer_open` | Box around the visible opening — front lip + tray interior. At this close range it's a large, easy-to-box region — label even when only partially open. |
| `drawer_closed` | Box around the drawer front panel. |
| `hand_in_zone` | Full hand + wrist wherever it enters the register/drawer area. At this mount, hands typically enter from the bottom or side of frame reaching across the counter. Label each hand separately. |
| `bill_visible` | One tight box per bill. Bills are large and clearly resolved at this range — label even partially visible or partially occluded ones. |
| `register_surface` | One box covering the visible counter top — a background context class. The register's own screen is usually out of frame at this mount; don't force it in. |

Coins are out of scope — do not label them. Minimum counts: `hand_in_zone` 300+, `bill_visible` 300+, `drawer_open/closed` 200+ each, `register_surface` 100+. Objects are large and easy to label at this range, so expect fewer discards at review time than a distant mount would produce.

### Step 3 — Split into train/val

```bash
python scripts/split_dataset.py --src ./dataset/raw/<session>
# Populates dataset/images/{train,val} and dataset/labels/{train,val}
# Prints per-class annotation counts; warns on counts < 100
```

Then edit `training/data.yaml` — set `path:` to the absolute path of `dataset/`.

### Step 4 — Train on GPU machine

```bash
# pip install ultralytics torch torchvision
python training/train.py --epochs 120 --batch 16 --device 0
python training/train.py --resume                        # resume interrupted run
python training/train.py --base yolov8s.pt --epochs 150  # larger model if needed
```

Output: `training/runs/cashguard_v1/weights/best.pt`

Augmentation is tuned for a **fixed screen-top mount, close range**: minimal rotation (degrees=2°, no vertical flip) since the camera itself never moves, and a modest scale/translate range (±15%/±5%) since the operator stays at roughly a fixed distance from the camera while working the register. Strong photometric variation (hsv_v=0.55) remains for lighting shifts across shifts and seasons. `fliplr=0.5` is valid only if the mount is centred on the register — if it's offset to one side, set `fliplr=0.0` instead.

### Step 5 — Evaluate

```bash
python training/evaluate.py --weights training/runs/cashguard_v1/weights/best.pt
```

Production thresholds (defined in `evaluate.py` — adjust if needed):

| Class | Min mAP50 | Min Recall |
|---|---|---|
| `drawer_open` | 0.80 | 0.75 |
| `drawer_closed` | 0.80 | 0.75 |
| `hand_in_zone` | 0.75 | **0.80** |
| `bill_visible` | 0.70 | 0.75 |
| `register_surface` | 0.70 | 0.65 |

Failing classes → collect more labeled images and retrain.

### Step 6 — Export and deploy

```bash
bash scripts/deploy_model.sh \
  --weights training/runs/cashguard_v1/weights/best.pt \
  --pi pi@<pi-ip> \
  --version v1
```

What it does:
1. `yolo export` → `cashguard_v1_<date>.onnx`
2. Validates ONNX output shape (fails loudly if `nc ≠ 6`)
3. Attempts Hailo HEF conversion if `hailo_model_zoo` is present
4. `scp` → `/opt/cashguard/models/` on the Pi
5. Patches `model_path` and `model_version` in `config.yaml`
6. `sudo systemctl restart cashguard`

Export only (no deploy):
```bash
bash scripts/deploy_model.sh --weights best.pt --pi unused --no-deploy
```

Roll back to previous model:
```bash
ssh pi@<pi-ip> 'sudo sed -i "s|cashguard_v1.*\.onnx|yolov8n.onnx|" /opt/cashguard/config/config.yaml \
  && sudo systemctl restart cashguard'
```

---

## Deployment (initial Pi setup)

```bash
scp -r . pi@<pi-ip>:~/cashguard-basic/
ssh pi@<pi-ip> 'cd ~/cashguard-basic && bash setup_cashguard.sh'
```

`setup_cashguard.sh` is idempotent — safe to re-run after changes.

Post-setup checklist:
1. Fill in `/etc/cashguard/.env` with SMTP credentials
2. `python3 scripts/test_camera.py` — verify camera
3. `bash scripts/download_model.sh` — install COCO test model
4. `python3 scripts/calibrate_zones.py` — set zone coordinates for your camera position
5. `sudo systemctl start cashguard`
6. Open `http://<pi-ip>:5000`

---

## Development workflow

| Task | Command |
|---|---|
| Push config change | `scp config/config.yaml pi@<pi-ip>:/opt/cashguard/config/` then `sudo systemctl restart cashguard` |
| Push zone change | `scp config/zones.json pi@<pi-ip>:/opt/cashguard/config/` — hot-reloads, no restart |
| Live logs | `journalctl -u cashguard -f` |
| Application log | `tail -f /data/cashguard/logs/cashguard.log` |
| Service restart | `sudo systemctl restart cashguard` |
| Run dashboard standalone | `/opt/cashguard/venv/bin/python /opt/cashguard/dashboard/server.py` |

---

## Code conventions

- No `print()` in production code — use `logging`. Exception: `scripts/test_camera.py` and `scripts/calibrate_zones.py`.
- All threading shared state protected by `threading.Lock`.
- Config values read from the `config` dict at construction — no module-level tunable constants.
- Secrets only from `os.environ.get(...)` — never from `config.yaml`.
- All file paths absolute.
- Python 3.11+ only.
- Module-level docstring on every `.py` file explaining what it does.

---

## What does NOT exist yet

- **Dashboard authentication** — `require_auth: false` in config; the `/health` and `/clips/` endpoints are unauthenticated.
- **Multi-camera support** — one camera instance, one register.
- **Cloud sync / remote storage** — clips and events are local only.
