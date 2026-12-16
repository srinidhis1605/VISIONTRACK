"""Pretrained YOLO two-wheeler detector wrapper (detection only; never model.track())."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from ultralytics import YOLO

from module1_tracking.geometry import Detection

DEFAULT_TARGET_CLASSES: tuple[str, ...] = ("bicycle", "motorcycle")


class TwoWheelerDetector:
    """Wrapper around Ultralytics YOLO for bicycle/motorcycle detection only."""

    def __init__(
        self,
        weights_path: str = "yolo26n.pt",
        conf_threshold: float = 0.15,
        nms_iou_threshold: float = 0.5,
        imgsz: int = 960,
        target_classes: Sequence[str] = DEFAULT_TARGET_CLASSES,
        device: str | None = None,
    ) -> None:
        self.weights_path = weights_path
        self.conf_threshold = float(conf_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.imgsz = int(imgsz)
        self.device = device
        self.model = YOLO(weights_path)

        # Resolve class IDs dynamically from the checkpoint's label map.
        self.target_class_ids: dict[int, str] = {}
        target_set = {name.lower() for name in target_classes}
        names = self.model.names
        items: Iterable[tuple[int, str]] = (
            names.items() if isinstance(names, dict) else enumerate(names)
        )
        for cls_id, cls_name in items:
            if str(cls_name).lower() in target_set:
                self.target_class_ids[int(cls_id)] = str(cls_name)

        if not self.target_class_ids:
            raise ValueError(
                f"None of target_classes={target_classes} found in model names: {self.model.names}"
            )

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int = 0,
    ) -> list[Detection]:
        """Run YOLO detection on a single BGR image and return filtered two-wheeler records."""
        predict_kwargs: dict[str, object] = {
            "source": frame_bgr,
            "conf": self.conf_threshold,
            "iou": self.nms_iou_threshold,
            "imgsz": self.imgsz,
            "classes": sorted(self.target_class_ids.keys()),
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        # Detection only — never invoke model.track().
        results = self.model.predict(**predict_kwargs)
        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        detections: list[Detection] = []
        for box in result.boxes:
            cls_id = int(box.cls.item())
            if cls_id not in self.target_class_ids:
                continue
            xyxy = box.xyxy[0].detach().cpu().numpy().astype(float)
            confidence = float(box.conf.item())
            detections.append(
                Detection(
                    frame_index=frame_index,
                    class_id=cls_id,
                    class_name=self.target_class_ids[cls_id],
                    confidence=confidence,
                    bbox_xyxy=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                )
            )
        return detections
