"""
Standalone camera verification script.
Run without the full CashGuard stack:  python3 scripts/test_camera.py

Default camera is the ELP-USB130W01MT-BFV (USB/v4l2, 2.8-12mm manual varifocal
lens). Use --backend picamera2 for a CSI-connected Pi Camera instead.
"""

import argparse
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CashGuard camera test")
    parser.add_argument("--backend", default="v4l2", choices=["v4l2", "picamera2"],
                        help="Camera backend: v4l2 (USB, default) | picamera2 (CSI)")
    parser.add_argument("--device", type=int, default=0,
                        help="v4l2 device index (default: 0 = /dev/video0)")
    parser.add_argument("--res", default="1280x720",
                        help="Resolution WxH (default: 1280x720)")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="Camera FPS (default: 30)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        w_str, h_str = args.res.lower().split("x")
        cam_w, cam_h = int(w_str), int(h_str)
    except ValueError:
        print("ERROR: --res must be WxH e.g. 1280x720", file=sys.stderr)
        sys.exit(1)

    print("CashGuard camera test")
    print("=" * 40)

    picam2 = None
    cap = None
    last_frame = None

    if args.backend == "v4l2":
        try:
            import cv2
        except ImportError as exc:
            print(f"IMPORT ERROR: {exc}")
            print("Camera FAILED — opencv-python not installed")
            sys.exit(1)

        cap = cv2.VideoCapture(args.device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if not cap.isOpened():
            print(f"INIT ERROR: could not open v4l2 device {args.device}")
            print("Camera FAILED — could not initialise")
            sys.exit(1)
        print(f"USB camera opened: device={args.device} requested {cam_w}x{cam_h} @ {args.fps:.0f}fps")

        def _capture():
            ret, bgr = cap.read()
            return bgr if ret else None

    else:  # picamera2
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            print(f"IMPORT ERROR: {exc}")
            print("Camera FAILED — picamera2 not installed")
            sys.exit(1)

        try:
            picam2 = Picamera2()
            cam_cfg = picam2.create_video_configuration(
                main={"format": "RGB888", "size": (cam_w, cam_h)},
                controls={"FrameRate": args.fps},
            )
            picam2.configure(cam_cfg)
            picam2.start()
        except Exception as exc:
            print(f"INIT ERROR: {exc}")
            print("Camera FAILED — could not initialise")
            sys.exit(1)

        import cv2

        def _capture():
            return cv2.cvtColor(picam2.capture_array(), cv2.COLOR_RGB2BGR)

    print("Camera initialised — capturing 5 frames...")
    timestamps = []

    for i in range(5):
        frame = _capture()
        if frame is None:
            print(f"  Frame {i+1}: read failed")
            continue
        timestamps.append(time.time())
        last_frame = frame
        h, w = frame.shape[:2]
        print(f"  Frame {i+1}: {w}x{h}  channels={frame.shape[2] if frame.ndim == 3 else 1}")

    if picam2 is not None:
        picam2.stop()
    if cap is not None:
        cap.release()

    if len(timestamps) >= 2:
        elapsed = timestamps[-1] - timestamps[0]
        fps = (len(timestamps) - 1) / elapsed if elapsed > 0 else 0.0
        print(f"\nMeasured FPS: {fps:.1f}")

    if last_frame is not None:
        try:
            import cv2
            out = "/tmp/cashguard_test_frame.jpg"
            cv2.imwrite(out, last_frame)
            print(f"Test frame saved: {out}")
            print("Check this frame to confirm the lens focus/zoom ring is set correctly —")
            print("the ELP's varifocal lens has no software autofocus.")
        except Exception as exc:
            print(f"Could not save test frame: {exc}")
    else:
        print("\nNo frames captured — camera FAILED")
        sys.exit(1)

    print("\nCamera OK")


if __name__ == "__main__":
    main()
