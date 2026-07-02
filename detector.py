"""
YOLOv8 inference wrapper supporting ONNX and Hailo backends.
Detections are returned with normalized bbox coordinates (0.0-1.0).

Hailo backend requires:
  - model_path pointing to a .hef file (not .onnx)
  - hailort Python package installed (comes with hailort apt package)
  - Model compiled for hailo8 via deploy_model.sh / hailo_model_zoo

ONNX backend requires:
  - model_path pointing to a .onnx file
  - onnxruntime installed in the venv
"""

import logging
import time
from dataclasses import dataclass
from typing import Any, List, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

CLASS_NAMES: List[str] = [
    "drawer_open",
    "drawer_closed",
    "hand_in_zone",
    "bill_visible",
    "coin_visible",
    "register_surface",
]

# Hailo input tensor is uint8 (quantised); ONNX is float32.
# _preprocess_hailo() returns HWC uint8; _preprocess() returns NCHW float32.
_HAILO_INPUT_H = 640
_HAILO_INPUT_W = 640


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple  # (x1, y1, x2, y2) normalized 0.0-1.0


class Detector:
    def __init__(self, config: dict) -> None:
        self.backend = config.get("model_backend", "onnx")
        self.model_path = config.get("model_path", "/opt/cashguard/models/yolov8n.onnx")
        self.conf_threshold = config.get("conf_threshold", 0.45)
        self.iou_threshold = config.get("iou_threshold", 0.45)

        # ONNX state
        self._session: Optional[Any] = None
        self._input_name: str = ""

        # Hailo state
        self._hailo_vdevice: Optional[Any] = None
        self._hailo_configured: Optional[Any] = None
        self._hailo_input_name: str = ""
        self._hailo_output_name: str = ""

        if self.backend == "onnx":
            self._init_onnx()
        elif self.backend == "hailo":
            self._init_hailo()
        else:
            raise ValueError(f"Unknown model backend: {self.backend!r}")

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------

    def _init_onnx(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 2
        opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        out_shape = self._session.get_outputs()[0].shape
        num_classes = out_shape[1] - 4 if out_shape and len(out_shape) >= 2 else "?"
        log.info("ONNX model loaded: %s  (model classes=%s)", self.model_path, num_classes)

    def _init_hailo(self) -> None:
        try:
            from hailo_platform import VDevice, HEF  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "hailo_platform package not found. "
                "Install hailort: sudo apt install hailort && pip install hailort"
            ) from exc

        from hailo_platform import VDevice

        if not self.model_path.endswith(".hef"):
            raise ValueError(
                f"Hailo backend requires a .hef model file, got: {self.model_path}\n"
                "Convert your ONNX model using: bash scripts/deploy_model.sh"
            )

        log.info("Initialising Hailo device...")
        self._hailo_vdevice = VDevice()

        infer_model = self._hailo_vdevice.create_infer_model(self.model_path)
        infer_model.set_batch_size(1)

        # Capture input/output stream names for later use
        input_infos  = infer_model.input_vstream_infos
        output_infos = infer_model.output_vstream_infos

        if not input_infos or not output_infos:
            raise RuntimeError("HEF has no input/output vstreams — check the model file")

        self._hailo_input_name  = input_infos[0].name
        self._hailo_output_name = output_infos[0].name

        self._hailo_configured = infer_model.configure()

        log.info(
            "Hailo model loaded: %s  input=%s  output=%s",
            self.model_path,
            self._hailo_input_name,
            self._hailo_output_name,
        )

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Resize to 640×640, normalise to [0,1], return NCHW float32 (ONNX)."""
        img = cv2.resize(frame, (640, 640))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))   # HWC → CHW
        return np.expand_dims(img, axis=0)   # → (1, 3, 640, 640)

    def _preprocess_hailo(self, frame: np.ndarray) -> np.ndarray:
        """Resize to 640×640, keep uint8 HWC (Hailo quantised input)."""
        return cv2.resize(frame, (_HAILO_INPUT_W, _HAILO_INPUT_H))

    # ------------------------------------------------------------------
    # Post-processing
    # ------------------------------------------------------------------

    def _parse_yolov8_output(
        self, output: np.ndarray, orig_h: int, orig_w: int
    ) -> List[Detection]:
        """Parse YOLOv8 output tensor [1, num_classes+4, 8400] into Detection list."""
        pred = output[0].T  # (8400, num_classes+4)

        boxes_raw = pred[:, :4]        # cx, cy, w, h in pixel space (640×640)
        class_scores = pred[:, 4:]     # per-class confidence

        best_class = np.argmax(class_scores, axis=1)
        best_conf = class_scores[np.arange(len(best_class)), best_class]

        mask = best_conf >= self.conf_threshold
        if not mask.any():
            return []

        boxes_raw = boxes_raw[mask]
        best_class = best_class[mask]
        best_conf = best_conf[mask]

        # Convert cx,cy,w,h → x1,y1,x2,y2 (normalised)
        cx, cy, w, h = boxes_raw[:, 0], boxes_raw[:, 1], boxes_raw[:, 2], boxes_raw[:, 3]
        x1 = np.clip((cx - w / 2) / 640, 0.0, 1.0)
        y1 = np.clip((cy - h / 2) / 640, 0.0, 1.0)
        x2 = np.clip((cx + w / 2) / 640, 0.0, 1.0)
        y2 = np.clip((cy + h / 2) / 640, 0.0, 1.0)

        raw_dets: List[Detection] = []
        for i in range(len(best_conf)):
            cid = int(best_class[i])
            raw_dets.append(Detection(
                class_id=cid,
                class_name=CLASS_NAMES[cid % len(CLASS_NAMES)],
                confidence=float(best_conf[i]),
                bbox=(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
            ))

        return self._nms(raw_dets)

    def _nms(self, detections: List[Detection]) -> List[Detection]:
        """Per-class greedy NMS."""
        if not detections:
            return []

        by_class: dict[int, List[Detection]] = {}
        for d in detections:
            by_class.setdefault(d.class_id, []).append(d)

        kept: List[Detection] = []
        for cls_dets in by_class.values():
            cls_dets.sort(key=lambda d: d.confidence, reverse=True)
            while cls_dets:
                best = cls_dets.pop(0)
                kept.append(best)
                cls_dets = [
                    d for d in cls_dets
                    if self._iou(best.bbox, d.bbox) < self.iou_threshold
                ]
        return kept

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0.0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)

    # ------------------------------------------------------------------
    # Hailo inference
    # ------------------------------------------------------------------

    def _detect_hailo(self, frame: np.ndarray) -> List[Detection]:
        """Run one frame through the Hailo-8 NPU and return detections."""
        img = self._preprocess_hailo(frame)          # uint8 HWC 640×640
        orig_h, orig_w = frame.shape[:2]

        bindings = self._hailo_configured.create_bindings()
        bindings.input(self._hailo_input_name).set_buffer(img)
        self._hailo_configured.run([bindings], timeout_ms=1000)

        raw: np.ndarray = bindings.output(self._hailo_output_name).get_buffer()

        # Hailo may return the tensor in different shapes depending on the
        # compilation post-processing flags:
        #
        #   Shape [nc+4, 8400]  — raw YOLOv8 head (no SDK post-proc)
        #                          → feed directly to _parse_yolov8_output
        #
        #   Shape [N, 6]        — SDK-decoded boxes (x1,y1,x2,y2,conf,class_id)
        #                          → call _parse_decoded_output
        #
        # Check which shape is present and route accordingly.
        if raw.ndim == 2 and raw.shape[1] == 6:
            # SDK post-processing was baked in during hailo_model_zoo compilation
            return self._parse_decoded_output(raw)
        else:
            # Raw head tensor — same format as ONNX; add batch dim if missing
            if raw.ndim == 2:
                raw = raw[np.newaxis, ...]            # → (1, nc+4, 8400)
            return self._parse_yolov8_output(raw, orig_h, orig_w)

    def _parse_decoded_output(self, raw: np.ndarray) -> List[Detection]:
        """Parse SDK-decoded output: each row is [x1, y1, x2, w, h, class_id, conf].
        Hailo Model Zoo v3+ emits [x1, y1, x2, y2, conf, class_id] normalised."""
        dets: List[Detection] = []
        for row in raw:
            # Tolerate both column orderings emitted by different hailomz versions
            if row.shape[0] == 6:
                x1, y1, x2, y2, conf, cid = row
            else:
                continue
            if conf < self.conf_threshold:
                continue
            cid = int(cid)
            dets.append(Detection(
                class_id=cid,
                class_name=CLASS_NAMES[cid % len(CLASS_NAMES)],
                confidence=float(conf),
                bbox=(float(x1), float(y1), float(x2), float(y2)),
            ))
        return self._nms(dets)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        orig_h, orig_w = frame.shape[:2]
        t0 = time.perf_counter()

        if self.backend == "onnx":
            blob = self._preprocess(frame)
            outputs = self._session.run(None, {self._input_name: blob})
            dets = self._parse_yolov8_output(outputs[0], orig_h, orig_w)
        elif self.backend == "hailo":
            dets = self._detect_hailo(frame)
        else:
            raise NotImplementedError(f"Backend {self.backend} not implemented")

        elapsed_ms = (time.perf_counter() - t0) * 1000
        log.debug("Inference %.1f ms → %d detections", elapsed_ms, len(dets))
        return dets
