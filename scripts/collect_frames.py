"""
Frame collection tool for CashGuard training data.
Run this ON the Raspberry Pi to capture frames from the live camera.

CAMERA MOUNTING REQUIREMENT
    The camera must be physically installed at its production position
    (mounted above/on the register screen, close range ~1-2 ft from the
    counter, facing the operator and angled down to frame the operator,
    the counter top, and the drawer) before running this script. Frames
    captured from any other position are NOT valid training data and will
    degrade model accuracy.

WHAT TO CAPTURE PER SESSION
    Vary these across sessions to build a robust dataset:
      - Drawer fully open, half open, just cracked
      - Drawer closed
      - Hand reaching into drawer (from left, right, both)
      - Bills in drawer: $1 $5 $10 $20 $50 $100, flat and crumpled
      - Drawer empty, partially filled, fully stocked
      - Lighting: morning, midday, evening, store open/closed transitions
      - Multiple operators (different hand size, skin tone, sleeve length)

Controls (press key while the preview window is focused):
    SPACE  — capture current frame
    z      — toggle zone overlay
    q      — quit and print summary

Usage:
    # ELP-USB130W01MT-BFV (USB, default)
    python3 scripts/collect_frames.py
    python3 scripts/collect_frames.py --device 1        # if it enumerates as /dev/video1
    python3 scripts/collect_frames.py --note "morning_bills_operator_A"

    # Pi Camera Module 3 (CSI ribbon cable)
    python3 scripts/collect_frames.py --backend picamera2
    python3 scripts/collect_frames.py --out /home/pi/cashguard_frames --backend picamera2

Output structure:
    <out>/<session>/
        ├── frame_000001.jpg
        ├── frame_000002.jpg
        └── ...

After collection, transfer frames to the training machine and label them
with LabelImg, Roboflow, or CVAT before running training/train.py.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

log = logging.getLogger("collect_frames")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DEFAULT_OUT = Path.home() / "cashguard_frames"
ZONES_PATH  = Path("/opt/cashguard/config/zones.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture frames for CashGuard training")
    parser.add_argument("--out",     default=str(DEFAULT_OUT),
                        help=f"Output root directory (default: {DEFAULT_OUT})")
    parser.add_argument("--note",    default="",
                        help="Session label appended to directory name (e.g. 'morning_shift')")
    parser.add_argument("--fps",     type=float, default=30.0,
                        help="Camera FPS (default: 30)")
    parser.add_argument("--res",     default="1280x720",
                        help="Resolution WxH (default: 1280x720 — matches production camera_resolution)")
    parser.add_argument("--backend", default="v4l2", choices=["v4l2", "picamera2"],
                        help="Camera backend: v4l2 (USB, default) | picamera2 (CSI)")
    parser.add_argument("--device",  type=int, default=0,
                        help="v4l2 device index (default: 0 = /dev/video0)")
    return parser.parse_args()


def load_zones() -> dict:
    if not ZONES_PATH.exists():
        return {}
    import json
    with open(ZONES_PATH) as fh:
        data = json.load(fh)
    return data.get("zones", {})


def draw_zones(frame, zones: dict):
    import cv2
    COLOURS = {
        "person_zone":      (200, 200,   0),
        "register_surface": (  0, 200, 200),
        "cash_zone":        (  0,   0, 255),
        "exit_zone":        (255,   0, 200),
    }
    h, w = frame.shape[:2]
    out = frame.copy()
    for name, zone in zones.items():
        if not zone.get("enabled", True):
            continue
        x1, y1, x2, y2 = zone["bbox"]
        colour = COLOURS.get(name, (180, 180, 180))
        cv2.rectangle(out, (int(x1*w), int(y1*h)), (int(x2*w), int(y2*h)), colour, 2)
        cv2.putText(out, name, (int(x1*w)+4, int(y1*h)+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return out


def main() -> None:
    args = parse_args()

    try:
        import cv2
    except ImportError:
        print("ERROR: opencv-python not installed.\n  pip install opencv-python", file=sys.stderr)
        sys.exit(1)

    # Parse resolution
    try:
        w_str, h_str = args.res.lower().split("x")
        cam_w, cam_h = int(w_str), int(h_str)
    except ValueError:
        print("ERROR: --res must be WxH e.g. 640x480", file=sys.stderr)
        sys.exit(1)

    # Create session directory
    ts = time.strftime("%Y%m%d_%H%M%S")
    session_name = f"{ts}_{args.note}" if args.note else ts
    session_dir  = Path(args.out) / session_name
    session_dir.mkdir(parents=True, exist_ok=True)
    log.info("Session directory: %s", session_dir)

    zones = load_zones()
    if not zones:
        log.warning("zones.json not found or empty — no overlay available")

    # --- Camera init ---
    picam2 = None
    cap    = None

    if args.backend == "v4l2":
        cap = cv2.VideoCapture(args.device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if not cap.isOpened():
            print(f"ERROR: Cannot open camera device {args.device}", file=sys.stderr)
            sys.exit(1)
        log.info("USB camera opened: device=%d %dx%d @ %.0ffps", args.device, cam_w, cam_h, args.fps)
        time.sleep(0.5)  # warm up

        def read_frame_bgr():
            ret, frame = cap.read()
            return frame if ret else None

    else:  # picamera2
        try:
            from picamera2 import Picamera2
        except ImportError:
            print("ERROR: picamera2 not installed — use --backend v4l2 for USB cameras.", file=sys.stderr)
            sys.exit(1)
        picam2 = Picamera2()
        picam2.configure(picam2.create_video_configuration(
            main={"format": "RGB888", "size": (cam_w, cam_h)},
            controls={"FrameRate": args.fps},
        ))
        picam2.start()
        log.info("CSI camera started: %dx%d @ %.0ffps", cam_w, cam_h, args.fps)
        time.sleep(0.5)  # warm up

        def read_frame_bgr():
            return cv2.cvtColor(picam2.capture_array(), cv2.COLOR_RGB2BGR)

    frame_count  = 0
    show_zones   = True
    window_title = "CashGuard frame capture — SPACE=capture  Z=zones  Q=quit"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, cam_w, cam_h)

    print("\nControls:")
    print("  SPACE — capture frame")
    print("  Z     — toggle zone overlay")
    print("  Q     — quit")
    print()

    try:
        while True:
            frame_bgr = read_frame_bgr()
            if frame_bgr is None:
                log.error("Camera read failed — skipping")
                continue

            display = draw_zones(frame_bgr, zones) if (show_zones and zones) else frame_bgr.copy()

            # Status bar
            status = f"Captured: {frame_count}  |  SPACE=capture  Z=zones  Q=quit"
            cv2.putText(display, status, (8, cam_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

            cv2.imshow(window_title, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("z"):
                show_zones = not show_zones
                log.info("Zone overlay: %s", "ON" if show_zones else "OFF")

            elif key == ord(" "):
                frame_count += 1
                filename = session_dir / f"frame_{frame_count:06d}.jpg"
                cv2.imwrite(str(filename), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                log.info("Saved %s", filename.name)

                # Brief green flash to confirm capture
                flash = display.copy()
                cv2.rectangle(flash, (0, 0), (cam_w, cam_h), (0, 255, 0), 6)
                cv2.imshow(window_title, flash)
                cv2.waitKey(80)

    finally:
        if picam2 is not None:
            picam2.stop()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    print(f"\n{'='*50}")
    print(f"Session complete: {frame_count} frames saved")
    print(f"Directory: {session_dir}")
    print()
    print("Next steps:")
    print("  1. Transfer frames to your labeling machine:")
    print(f"     scp -r pi@<pi-ip>:{session_dir} ./dataset/raw/")
    print()
    print("  2. Label with LabelImg (YOLO format):")
    print("     pip install labelImg")
    print(f"     labelImg ./dataset/raw/{session_name}  ./training/classes.txt")
    print()
    print("  3. Or upload to Roboflow / CVAT for team labeling.")
    print()
    print("  4. Once labeled, split into train/val:")
    print(f"     python scripts/split_dataset.py --src ./dataset/raw/{session_name}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
