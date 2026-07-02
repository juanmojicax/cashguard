"""
Standalone camera verification script.
Run without the full CashGuard stack:  python3 scripts/test_camera.py
"""

import sys
import time


def main() -> None:
    print("CashGuard camera test")
    print("=" * 40)

    try:
        from picamera2 import Picamera2
    except ImportError as exc:
        print(f"IMPORT ERROR: {exc}")
        print("Camera FAILED — picamera2 not installed")
        sys.exit(1)

    try:
        picam2 = Picamera2()
        cam_cfg = picam2.create_video_configuration(
            main={"format": "RGB888", "size": (640, 480)},
            controls={"FrameRate": 30},
        )
        picam2.configure(cam_cfg)
        picam2.start()
    except Exception as exc:
        print(f"INIT ERROR: {exc}")
        print("Camera FAILED — could not initialise")
        sys.exit(1)

    print("Camera initialised — capturing 5 frames...")
    timestamps = []
    last_frame = None

    for i in range(5):
        t0 = time.time()
        frame = picam2.capture_array()
        timestamps.append(time.time())
        last_frame = frame
        h, w = frame.shape[:2]
        print(f"  Frame {i+1}: {w}x{h}  channels={frame.shape[2] if frame.ndim == 3 else 1}")

    picam2.stop()

    if len(timestamps) >= 2:
        elapsed = timestamps[-1] - timestamps[0]
        fps = (len(timestamps) - 1) / elapsed if elapsed > 0 else 0.0
        print(f"\nMeasured FPS: {fps:.1f}")

    # Save test frame
    if last_frame is not None:
        try:
            import cv2
            out = "/tmp/cashguard_test_frame.jpg"
            cv2.imwrite(out, cv2.cvtColor(last_frame, cv2.COLOR_RGB2BGR))
            print(f"Test frame saved: {out}")
        except Exception as exc:
            print(f"Could not save test frame: {exc}")

    print("\nCamera OK")


if __name__ == "__main__":
    main()
