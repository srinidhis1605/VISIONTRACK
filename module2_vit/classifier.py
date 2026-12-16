"""Pretrained Vision Transformer (ViT-Base/16) classifier wrapper using PyTorch & Transformers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, ViTForImageClassification

DEFAULT_VIT_MODEL_ID: str = "google/vit-base-patch16-224"


@dataclass(frozen=True)
class ViTClassificationOutput:
    """Classification output and per-layer attention tensors from ViT-Base/16."""

    model_id: str
    predicted_id: int
    predicted_label: str
    confidence: float
    top_k: list[dict[str, object]]
    attentions: tuple[torch.Tensor, ...]
    num_layers: int
    num_heads: int
    num_tokens: int
    patch_size: int
    model_input_size: int


class ViTClassifier:
    """Pretrained ViT image classifier configured to emit eager attention weights."""

    def __init__(
        self,
        model_id: str = DEFAULT_VIT_MODEL_ID,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        # Explicit eager attention guarantees output_attentions=True returns attention tensors.
        self.model = ViTForImageClassification.from_pretrained(
            model_id,
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()

        self.patch_size = int(getattr(self.model.config, "patch_size", 16))
        self.image_size = int(getattr(self.model.config, "image_size", 224))

    def predict_pil(self, image: Image.Image, top_k: int = 5) -> ViTClassificationOutput:
        """Run forward pass on a PIL RGB image and return predictions + attention tensors."""
        rgb_image = image.convert("RGB")
        inputs = self.processor(images=rgb_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)

        logits = outputs.logits
        attentions = outputs.attentions
        if attentions is None or len(attentions) == 0:
            raise RuntimeError(
                "Model returned no attention tensors; verify attn_implementation='eager' and Transformers version."
            )

        first_shape = tuple(attentions[0].shape)
        if len(first_shape) != 4 or first_shape[0] != 1 or first_shape[2] != first_shape[3]:
            raise RuntimeError(f"Unexpected attention tensor shape: {first_shape}")

        probs = torch.softmax(logits[0], dim=-1)
        k = min(max(1, top_k), probs.numel())
        top_probs, top_ids = torch.topk(probs, k=k)

        id2label = self.model.config.id2label
        top_entries: list[dict[str, object]] = []
        for score, idx in zip(top_probs.tolist(), top_ids.tolist()):
            top_entries.append(
                {
                    "class_id": int(idx),
                    "label": str(id2label[int(idx)]),
                    "score": round(float(score), 6),
                }
            )

        pred_id = int(top_entries[0]["class_id"])
        pred_label = str(top_entries[0]["label"])
        confidence = float(top_entries[0]["score"])

        return ViTClassificationOutput(
            model_id=self.model_id,
            predicted_id=pred_id,
            predicted_label=pred_label,
            confidence=confidence,
            top_k=top_entries,
            attentions=tuple(a.detach().cpu() for a in attentions),
            num_layers=len(attentions),
            num_heads=int(first_shape[1]),
            num_tokens=int(first_shape[2]),
            patch_size=self.patch_size,
            model_input_size=self.image_size,
        )

    def predict_bgr(self, image_bgr: np.ndarray, top_k: int = 5) -> ViTClassificationOutput:
        """Convert an OpenCV BGR array to PIL RGB and run classification + attention extraction."""
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return self.predict_pil(Image.fromarray(rgb), top_k=top_k)

    def predict_path(self, image_path: Path, top_k: int = 5) -> ViTClassificationOutput:
        """Load an image file from disk and run classification + attention extraction."""
        with Image.open(image_path) as img:
            return self.predict_pil(img.convert("RGB"), top_k=top_k)
