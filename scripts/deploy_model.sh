#!/usr/bin/env bash
# =============================================================================
# Export a trained CashGuard model to ONNX and deploy it to the Raspberry Pi.
# Run this on the TRAINING MACHINE (GPU PC / Mac / cloud instance), not the Pi.
#
# Usage:
#   bash scripts/deploy_model.sh --weights training/runs/cashguard_v1/weights/best.pt --pi pi@192.168.1.100
#   bash scripts/deploy_model.sh --weights best.pt --pi pi@cashguard.local --no-deploy
#   bash scripts/deploy_model.sh --weights best.pt --pi pi@192.168.1.100 --version v2
# =============================================================================

set -euo pipefail

RED='\033[0;31m'; GRN='\033[0;32m'; YLW='\033[1;33m'; NC='\033[0m'
die() { echo -e "${RED}ERROR${NC}: $*" >&2; exit 1; }
ok()  { echo -e "${GRN}OK${NC}    $*"; }
info(){ echo -e "       $*"; }

# --------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------
WEIGHTS=""
PI_HOST=""
VERSION=""
NO_DEPLOY=false
IMGSZ=640
OPSET=17

# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --weights)  WEIGHTS="$2";   shift 2 ;;
    --pi)       PI_HOST="$2";   shift 2 ;;
    --version)  VERSION="$2";   shift 2 ;;
    --no-deploy) NO_DEPLOY=true; shift ;;
    --imgsz)    IMGSZ="$2";     shift 2 ;;
    --opset)    OPSET="$2";     shift 2 ;;
    -h|--help)
      echo "Usage: deploy_model.sh --weights <best.pt> --pi <user@host> [--version v2] [--no-deploy]"
      exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "$WEIGHTS" ]] || die "--weights is required"
[[ -f "$WEIGHTS" ]] || die "weights file not found: $WEIGHTS"

if [[ "$NO_DEPLOY" == false ]]; then
  [[ -n "$PI_HOST" ]] || die "--pi is required unless --no-deploy is set"
fi

# --------------------------------------------------------------------------
# Derive version string from weights path if not given
# --------------------------------------------------------------------------
if [[ -z "$VERSION" ]]; then
  RUN_NAME=$(basename "$(dirname "$(dirname "$WEIGHTS")")")
  VERSION="${RUN_NAME}_$(date +%Y%m%d)"
fi

ONNX_NAME="cashguard_${VERSION}.onnx"
ONNX_OUT="$(dirname "$WEIGHTS")/$ONNX_NAME"

echo ""
echo "CashGuard model deployment"
echo "=========================="
info "Weights  : $WEIGHTS"
info "ONNX out : $ONNX_OUT"
info "Target   : ${PI_HOST:-'(no deploy)'}"
info "Version  : $VERSION"
info "imgsz    : $IMGSZ  opset: $OPSET"
echo ""

# --------------------------------------------------------------------------
# Step 1 — Export to ONNX
# --------------------------------------------------------------------------
echo "Step 1 — Exporting to ONNX..."

if ! command -v yolo &>/dev/null; then
  # Fall back to python -m
  YOLO_CMD="python -m ultralytics.cfg"
else
  YOLO_CMD="yolo"
fi

$YOLO_CMD export \
  model="$WEIGHTS" \
  format=onnx \
  imgsz="$IMGSZ" \
  opset="$OPSET" \
  simplify=True \
  dynamic=False

# Ultralytics puts the .onnx next to the .pt with the same stem
EXPORTED="${WEIGHTS%.pt}.onnx"
if [[ ! -f "$EXPORTED" ]]; then
  die "Export failed — $EXPORTED not found"
fi
mv "$EXPORTED" "$ONNX_OUT"
ok "Exported: $ONNX_OUT"

ONNX_SIZE=$(du -sh "$ONNX_OUT" | cut -f1)
info "Size: $ONNX_SIZE"

# --------------------------------------------------------------------------
# Step 2 — Validate the ONNX model locally
# --------------------------------------------------------------------------
echo ""
echo "Step 2 — Validating ONNX model..."

python3 - "$ONNX_OUT" <<'PYEOF'
import sys, numpy as np, onnxruntime as ort

path = sys.argv[1]
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
inp  = sess.get_inputs()[0]
out  = sess.get_outputs()[0]
print(f"  Input  : {inp.name}  shape={inp.shape}  type={inp.type}")
print(f"  Output : {out.name}  shape={out.shape}  type={out.type}")

# Smoke test with random input
dummy = np.random.rand(1, 3, 640, 640).astype(np.float32)
result = sess.run(None, {inp.name: dummy})
print(f"  Inference shape: {result[0].shape}")

nc = result[0].shape[1] - 4
print(f"  Model classes  : {nc}")
if nc != 6:
    print(f"  WARNING: expected 6 classes, got {nc}")
    print("  Check that you trained on the CashGuard dataset, not COCO.")
    sys.exit(1)
print("  ONNX validation OK")
PYEOF

ok "ONNX model validated"

# --------------------------------------------------------------------------
# Step 3 — Hailo conversion (optional, requires Hailo Model Zoo)
# --------------------------------------------------------------------------
echo ""
echo "Step 3 — Hailo HEF conversion (optional)"
if command -v hailo &>/dev/null || python3 -c "import hailo_sdk_client" 2>/dev/null; then
  info "Hailo SDK detected — attempting HEF conversion"
  HEF_OUT="${ONNX_OUT%.onnx}.hef"

  # Hailo conversion requires a calibration dataset
  CALIB_DIR="$(dirname "$WEIGHTS")/../../../dataset/images/val"
  if [[ ! -d "$CALIB_DIR" ]]; then
    echo -e "${YLW}WARN${NC}   Calibration dataset not found at $CALIB_DIR"
    echo "       Set CALIB_DIR to your val images directory to enable HEF conversion."
  else
    # This is a simplified conversion call — adjust for your hailo_model_zoo version
    hailo optimize "$ONNX_OUT" \
      --hw-arch hailo8 \
      --calib-path "$CALIB_DIR" \
      --output-model-script scripts/hailo_postprocess.alls \
      2>/dev/null || echo -e "${YLW}WARN${NC}   Hailo conversion failed — see Hailo Model Zoo docs."

    if [[ -f "$HEF_OUT" ]]; then
      ok "Hailo HEF: $HEF_OUT"
    fi
  fi
else
  info "Hailo SDK not found — skipping HEF conversion"
  info "To convert for Hailo-8: install hailo_model_zoo and re-run"
fi

# --------------------------------------------------------------------------
# Step 4 — Deploy to Raspberry Pi
# --------------------------------------------------------------------------
if [[ "$NO_DEPLOY" == true ]]; then
  echo ""
  echo -e "${YLW}Skipping deployment (--no-deploy).${NC}"
  echo "Manual deploy:"
  echo "  scp $ONNX_OUT ${PI_HOST:-'pi@<pi-ip>'}:/opt/cashguard/models/"
  echo "  ssh ${PI_HOST:-'pi@<pi-ip>'} 'sudo sed -i \"s|model_path:.*|model_path: /opt/cashguard/models/$ONNX_NAME|\" /opt/cashguard/config/config.yaml'"
  echo "  ssh ${PI_HOST:-'pi@<pi-ip>'} sudo systemctl restart cashguard"
  exit 0
fi

echo ""
echo "Step 4 — Deploying to $PI_HOST..."

# Copy ONNX to Pi
ssh "$PI_HOST" "sudo mkdir -p /opt/cashguard/models"
scp "$ONNX_OUT" "${PI_HOST}:/tmp/${ONNX_NAME}"
ssh "$PI_HOST" "sudo mv /tmp/${ONNX_NAME} /opt/cashguard/models/${ONNX_NAME} && sudo chown cashguard:cashguard /opt/cashguard/models/${ONNX_NAME}"
ok "Model copied to Pi"

# Update config.yaml on Pi
ssh "$PI_HOST" "sudo sed -i 's|^model_path:.*|model_path: /opt/cashguard/models/${ONNX_NAME}|' /opt/cashguard/config/config.yaml"
ssh "$PI_HOST" "sudo sed -i 's|^model_version:.*|model_version: \"${VERSION}\"|' /opt/cashguard/config/config.yaml"
ok "config.yaml updated"

# Restart service
ssh "$PI_HOST" "sudo systemctl restart cashguard"
echo "Waiting for service to start..."
sleep 4

STATUS=$(ssh "$PI_HOST" "systemctl is-active cashguard" 2>/dev/null || true)
if [[ "$STATUS" == "active" ]]; then
  ok "cashguard service is running"
else
  echo -e "${YLW}WARN${NC}   Service status: $STATUS — check with: journalctl -u cashguard -n 50"
fi

echo ""
echo -e "${GRN}================================================${NC}"
echo -e "${GRN}  Deployment complete${NC}"
echo -e "${GRN}================================================${NC}"
echo "  Model   : $ONNX_NAME  ($ONNX_SIZE)"
echo "  Version : $VERSION"
echo "  Pi host : $PI_HOST"
echo ""
echo "  Verify:"
echo "    ssh $PI_HOST journalctl -u cashguard -f"
echo ""
echo "  To roll back:"
echo "    ssh $PI_HOST 'sudo sed -i \"s|${ONNX_NAME}|yolov8n.onnx|\" /opt/cashguard/config/config.yaml && sudo systemctl restart cashguard'"
