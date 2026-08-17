"""
CashGuard custom model training script.
Run this on a GPU machine, NOT on the Raspberry Pi.

Requirements (on the training machine):
    pip install ultralytics torch torchvision

Usage:
    python training/train.py
    python training/train.py --epochs 150 --batch 32 --device 0
    python training/train.py --resume                          # resume interrupted run
    python training/train.py --device cpu                      # CPU fallback (slow)
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CashGuard YOLOv8 model")
    parser.add_argument("--data",    default=str(REPO_ROOT / "training" / "data.yaml"),
                        help="Path to dataset YAML")
    parser.add_argument("--base",    default="yolov8n.pt",
                        help="Base model: yolov8n.pt | yolov8s.pt | yolov8m.pt")
    parser.add_argument("--epochs",  type=int, default=120,
                        help="Number of training epochs (default: 120)")
    parser.add_argument("--batch",   type=int, default=16,
                        help="Batch size — reduce if OOM (default: 16)")
    parser.add_argument("--imgsz",   type=int, default=640,
                        help="Input image size (default: 640)")
    parser.add_argument("--device",  default="0",
                        help="CUDA device index, 'cpu', or 'mps' (default: 0)")
    parser.add_argument("--workers", type=int, default=4,
                        help="DataLoader worker processes (default: 4)")
    parser.add_argument("--project", default=str(REPO_ROOT / "training" / "runs"),
                        help="Output project directory")
    parser.add_argument("--name",    default="cashguard_v1",
                        help="Run name (creates a sub-directory under --project)")
    parser.add_argument("--resume",  action="store_true",
                        help="Resume the most recent interrupted run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed.\n  pip install ultralytics", file=sys.stderr)
        sys.exit(1)

    # Verify dataset YAML exists and path is configured
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        print(f"ERROR: dataset YAML not found: {data_yaml}", file=sys.stderr)
        sys.exit(1)

    import yaml
    with open(data_yaml) as fh:
        dataset_cfg = yaml.safe_load(fh)

    dataset_path = Path(dataset_cfg.get("path", ""))
    if str(dataset_path) == "/absolute/path/to/cashguard-basic/dataset":
        print("ERROR: Edit the 'path' field in training/data.yaml before training.", file=sys.stderr)
        sys.exit(1)

    train_img_dir = dataset_path / "images" / "train"
    val_img_dir   = dataset_path / "images" / "val"
    if not train_img_dir.exists() or not any(train_img_dir.iterdir()):
        print(f"ERROR: No training images found at {train_img_dir}\n"
              f"  Run:  python scripts/split_dataset.py --src <collected_frames_dir>", file=sys.stderr)
        sys.exit(1)

    # Count images
    n_train = len(list(train_img_dir.glob("*.jpg")) + list(train_img_dir.glob("*.png")))
    n_val   = len(list(val_img_dir.glob("*.jpg")) + list(val_img_dir.glob("*.png"))) if val_img_dir.exists() else 0
    print(f"Dataset: {n_train} train  {n_val} val  — {data_yaml}")
    print(f"Base model : {args.base}")
    print(f"Output     : {args.project}/{args.name}")
    print()

    if args.resume:
        last_run = sorted(Path(args.project).rglob("last.pt"))
        if not last_run:
            print("ERROR: No interrupted run found to resume.", file=sys.stderr)
            sys.exit(1)
        resume_path = last_run[-1]
        print(f"Resuming from {resume_path}")
        model = YOLO(str(resume_path))
        model.train(resume=True)
        return

    model = YOLO(args.base)

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=False,
        patience=25,         # early stopping if no improvement for 25 epochs
        save=True,
        save_period=10,      # checkpoint every 10 epochs
        cache=True,          # cache images in RAM for faster training
        verbose=True,

        # Optimiser
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,

        # Loss weights — up-weight hand/bill detection
        cls=0.5,
        box=7.5,
        dfl=1.5,

        # Augmentation — tuned for FIXED screen-top camera mount (~1-2 ft from
        # the counter, ELP-USB130W01MT-BFV)
        #
        # Camera is mounted above the register screen and never moves, so
        # rotation/shear/perspective stay minimal. At this close range the
        # operator stays at roughly a fixed distance from the camera (standing
        # at the register to work it), so scale/translate variation is
        # tighter than a wide-scene ceiling mount would need.
        # Photometric augmentation remains strong to cover lighting changes
        # across shifts, seasons, and lamp age.
        hsv_h=0.015,         # slight hue shift (fluorescent lamp colour drift)
        hsv_s=0.7,           # saturation variation (lighting intensity)
        hsv_v=0.55,          # strong brightness variation — day/night shifts,
                             #   store open/closed, lamp flicker
        degrees=2.0,         # ±2° only — camera is physically fixed; small
                             #   value covers minor installation imprecision
        translate=0.05,      # ±5% — operator position at the register is
                             #   fairly consistent at this close, fixed range
        scale=0.15,          # ±15% — modest depth variation as the operator
                             #   leans toward/away from the drawer
        shear=0.5,           # near-zero — fixed mounting angle
        perspective=0.0001,  # minimal — camera plane does not change
        flipud=0.0,          # never — gravity is constant
        fliplr=0.5,          # valid only if the mount is centred on the
                             #   register; set to 0.0 if it's offset to one side
        mosaic=1.0,          # keep — helps small-object detection (bills)
        mixup=0.05,          # reduced — less useful with fixed-scene data
        copy_paste=0.15,     # paste hands/bills onto varied backgrounds
        erasing=0.35,        # simulate arm/object occlusion of drawer interior
        label_smoothing=0.05,
    )

    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    if best_weights.exists():
        print(f"\nTraining complete. Best weights: {best_weights}")
        print(f"Next step — export to ONNX:")
        print(f"  bash scripts/deploy_model.sh --weights {best_weights} --pi <pi-ip>")
    else:
        print("\nWARNING: best.pt not found — check training output for errors.")


if __name__ == "__main__":
    main()
