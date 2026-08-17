#!/usr/bin/env bash
# Download and convert YOLOv8n to ONNX for initial pipeline testing.
# NOTE: This is a COCO-pretrained model (80 classes).
# It will NOT reliably detect cash drawers, hands, or bills.
# Train and replace with the custom CashGuard model before production use.

set -euo pipefail

MODEL_DIR="/opt/cashguard/models"
PT_FILE="$MODEL_DIR/yolov8n.pt"
ONNX_FILE="$MODEL_DIR/yolov8n.onnx"
DOWNLOAD_URL="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"

echo "CashGuard model download script"
echo "================================"

mkdir -p "$MODEL_DIR"

if [ -f "$ONNX_FILE" ]; then
    echo "ONNX model already exists at $ONNX_FILE — skipping download."
    echo "Delete it to force re-download."
    exit 0
fi

echo "Downloading yolov8n.pt from Ultralytics..."
wget -q --show-progress -O "$PT_FILE" "$DOWNLOAD_URL"

echo "Converting to ONNX (imgsz=640, opset=17)..."
source /opt/cashguard/venv/bin/activate
yolo export model="$PT_FILE" format=onnx imgsz=640 opset=17 simplify=True

# Ultralytics exports to the same directory as the .pt file
EXPORTED="${PT_FILE%.pt}.onnx"
if [ -f "$EXPORTED" ] && [ "$EXPORTED" != "$ONNX_FILE" ]; then
    mv "$EXPORTED" "$ONNX_FILE"
fi

if [ -f "$ONNX_FILE" ]; then
    SIZE=$(du -sh "$ONNX_FILE" | cut -f1)
    echo ""
    echo "Model ready at $ONNX_FILE  ($SIZE)"
    echo ""
    echo "IMPORTANT: This is a COCO-pretrained model for pipeline testing only."
    echo "Class IDs 0-79 are mapped cyclically to CashGuard classes."
    echo "Train a custom model with these class labels before production use:"
    echo "  drawer_open, drawer_closed, hand_in_zone,"
    echo "  bill_visible, register_surface"
else
    echo "ERROR: ONNX export failed — $ONNX_FILE not found"
    exit 1
fi

# Clean up the .pt file to save space
rm -f "$PT_FILE"
