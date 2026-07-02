"""
Interactive zone calibration tool.
Captures a live frame, shows current zones, and lets you update coordinates.
Run standalone:  python3 scripts/calibrate_zones.py
"""

import json
import sys
from pathlib import Path

ZONES_PATH = Path("/opt/cashguard/config/zones.json")


def load_zones() -> dict:
    with open(ZONES_PATH) as fh:
        return json.load(fh)


def save_zones(data: dict) -> None:
    with open(ZONES_PATH, "w") as fh:
        json.dump(data, fh, indent=2)
    print(f"Zones saved to {ZONES_PATH}")


def draw_zones(frame, zones_data: dict):
    import cv2

    COLOURS = {
        "person_zone":      (200, 200,   0),
        "register_surface": (  0, 200, 200),
        "cash_zone":        (  0,   0, 255),
        "exit_zone":        (255,   0, 200),
    }
    h, w = frame.shape[:2]
    out = frame.copy()
    for name, zone in zones_data.get("zones", {}).items():
        if not zone.get("enabled", True):
            continue
        x1, y1, x2, y2 = zone["bbox"]
        pt1 = (int(x1 * w), int(y1 * h))
        pt2 = (int(x2 * w), int(y2 * h))
        colour = COLOURS.get(name, (180, 180, 180))
        cv2.rectangle(out, pt1, pt2, colour, 2)
        cv2.putText(out, name, (pt1[0] + 4, pt1[1] + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return out


def capture_frame():
    from picamera2 import Picamera2
    import cv2

    picam2 = Picamera2()
    cfg = picam2.create_still_configuration(main={"format": "RGB888", "size": (640, 480)})
    picam2.configure(cfg)
    picam2.start()
    frame = picam2.capture_array()
    picam2.stop()
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def parse_bbox(raw: str):
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("Expected 4 comma-separated values")
    x1, y1, x2, y2 = parts
    for v in (x1, y1, x2, y2):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Value {v} out of range [0.0, 1.0]")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("x2 must be > x1 and y2 must be > y1")
    return [x1, y1, x2, y2]


def main() -> None:
    import cv2

    if not ZONES_PATH.exists():
        print(f"ERROR: zones.json not found at {ZONES_PATH}")
        sys.exit(1)

    zones_data = load_zones()
    print(f"\nCurrent zones in {ZONES_PATH}:")
    for name, z in zones_data.get("zones", {}).items():
        bbox = z["bbox"]
        print(f"  {name:<20} bbox={bbox}  enabled={z.get('enabled', True)}")

    print("\nCapturing frame from camera...")
    try:
        frame = capture_frame()
    except Exception as exc:
        print(f"Camera error: {exc}")
        sys.exit(1)

    # Show current zones
    preview = draw_zones(frame, zones_data)
    cv2.imshow("Current zones (press any key to continue)", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Interactive update
    updated = False
    for zone_name in list(zones_data.get("zones", {}).keys()):
        current = zones_data["zones"][zone_name]["bbox"]
        print(f"\nZone: {zone_name}")
        print(f"  Current bbox: {current}")
        raw = input(
            f"  Enter new bbox as x1,y1,x2,y2 (0.0-1.0) — or press Enter to keep: "
        ).strip()

        if not raw:
            continue

        try:
            new_bbox = parse_bbox(raw)
        except ValueError as exc:
            print(f"  Invalid input ({exc}) — keeping current value")
            continue

        # Preview the new zone
        tmp = zones_data.copy()
        tmp["zones"] = {**zones_data["zones"], zone_name: {**zones_data["zones"][zone_name], "bbox": new_bbox}}
        preview2 = draw_zones(frame, tmp)
        cv2.imshow(f"Preview: {zone_name}", preview2)
        cv2.waitKey(1)

        confirm = input("  Save this zone? (y/n): ").strip().lower()
        cv2.destroyAllWindows()

        if confirm == "y":
            zones_data["zones"][zone_name]["bbox"] = new_bbox
            print(f"  Updated {zone_name} → {new_bbox}")
            updated = True
        else:
            print(f"  Keeping original for {zone_name}")

    if updated:
        save_zones(zones_data)
    else:
        print("\nNo changes made.")


if __name__ == "__main__":
    main()
