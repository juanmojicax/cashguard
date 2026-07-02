"""
Evaluate a trained CashGuard model against the validation set.
Prints per-class mAP, precision, recall, and confusion matrix.
Saves a visual confusion matrix to the run directory.

Usage:
    python training/evaluate.py --weights training/runs/cashguard_v1/weights/best.pt
    python training/evaluate.py --weights best.pt --data training/data.yaml --imgsz 640
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent

CLASS_NAMES = [
    "drawer_open",
    "drawer_closed",
    "hand_in_zone",
    "bill_visible",
    "coin_visible",
    "register_surface",
]

# Minimum acceptable thresholds for production deployment
THRESHOLDS = {
    "drawer_open":      {"mAP50": 0.80, "recall": 0.75},
    "drawer_closed":    {"mAP50": 0.80, "recall": 0.75},
    "hand_in_zone":     {"mAP50": 0.75, "recall": 0.80},  # high recall important
    "bill_visible":     {"mAP50": 0.70, "recall": 0.75},
    "coin_visible":     {"mAP50": 0.65, "recall": 0.65},
    "register_surface": {"mAP50": 0.70, "recall": 0.65},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CashGuard model")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--data",    default=str(REPO_ROOT / "training" / "data.yaml"))
    parser.add_argument("--imgsz",   type=int, default=640)
    parser.add_argument("--device",  default="0")
    parser.add_argument("--conf",    type=float, default=0.25,
                        help="Confidence threshold for evaluation")
    parser.add_argument("--iou",     type=float, default=0.45,
                        help="IoU threshold for NMS")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("pip install ultralytics", file=sys.stderr)
        sys.exit(1)

    weights = Path(args.weights)
    if not weights.exists():
        print(f"ERROR: weights not found: {weights}", file=sys.stderr)
        sys.exit(1)

    print(f"Evaluating {weights} on validation set...\n")
    model = YOLO(str(weights))

    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        plots=True,     # saves confusion matrix, PR curves to run dir
        save_json=True,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("PER-CLASS RESULTS")
    print("=" * 60)

    all_pass = True
    try:
        # metrics.box.maps  → mAP50 per class
        # metrics.box.p     → precision per class
        # metrics.box.r     → recall per class
        maps   = metrics.box.maps    if hasattr(metrics.box, "maps")  else []
        precs  = metrics.box.p       if hasattr(metrics.box, "p")     else []
        recalls= metrics.box.r       if hasattr(metrics.box, "r")     else []

        for i, name in enumerate(CLASS_NAMES):
            map50  = maps[i]    if i < len(maps)    else float("nan")
            prec   = precs[i]   if i < len(precs)   else float("nan")
            rec    = recalls[i] if i < len(recalls)  else float("nan")

            thresh = THRESHOLDS.get(name, {})
            map_ok = map50 >= thresh.get("mAP50", 0.0)
            rec_ok = rec   >= thresh.get("recall", 0.0)
            status = "PASS" if (map_ok and rec_ok) else "FAIL"
            if status == "FAIL":
                all_pass = False

            print(f"  {name:<20}  mAP50={map50:.3f}  P={prec:.3f}  R={rec:.3f}  [{status}]")

    except AttributeError as exc:
        print(f"  (Could not extract per-class metrics: {exc})")

    print()
    print(f"  Overall mAP50    : {metrics.box.map50:.4f}")
    print(f"  Overall mAP50-95 : {metrics.box.map:.4f}")
    print()

    if all_pass:
        print("VERDICT: All classes meet production thresholds. Ready to deploy.")
    else:
        print("VERDICT: One or more classes below threshold.")
        print("  -> Collect more images for failing classes and retrain.")

    print("=" * 60)
    print(f"\nPlots saved to: {weights.parent.parent / 'val'}")


if __name__ == "__main__":
    main()
