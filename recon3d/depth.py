"""Monocular depth with Depth Anything V2 (HuggingFace Transformers, PyTorch).

The network predicts *relative* inverse depth (disparity): correct up to an unknown
scale and shift per image. `align.py` turns it into depth that is consistent with
the SLAM map, which is what makes multi-frame fusion possible."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Base-hf"
# Weights are downloaded from HuggingFace at first use (not redistributed here).
# Licences of the weights: Small = Apache-2.0; Base and Large = CC-BY-NC-4.0 (non-commercial).
MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",  # 25M params
    "base": "depth-anything/Depth-Anything-V2-Base-hf",  # 98M params (default: best accuracy/speed here)
    "large": "depth-anything/Depth-Anything-V2-Large-hf",  # 335M params
}


class DepthEstimator:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None, input_size: int = 518,
                 half: bool | None = None):
        from transformers import AutoModelForDepthEstimation

        model_name = MODELS.get(model_name, model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = (self.device == "cuda") if half is None else half
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name).to(self.device).eval()
        if self.half:
            self.model = self.model.half()
        self.input_size = input_size  # multiple of the ViT patch size (14)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.last_ms = 0.0
        self.predict(np.zeros((self.input_size, self.input_size, 3), np.uint8))  # warm-up (CUDA kernels, cuDNN)

    def _input_shape(self, h: int, w: int) -> tuple[int, int]:
        # keep aspect ratio, shorter side = input_size, both sides multiples of 14
        s = self.input_size / min(h, w)
        return int(round(h * s / 14)) * 14, int(round(w * s / 14)) * 14

    @torch.inference_mode()
    def predict(self, bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 image -> relative disparity (H, W) float32, larger = closer."""
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        x = torch.from_numpy(bgr[:, :, ::-1].copy()).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        ih, iw = self._input_shape(h, w)
        x = F.interpolate(x, size=(ih, iw), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mean) / self.std
        if self.half:
            x = x.half()
        out = self.model(pixel_values=x).predicted_depth  # (1, ih, iw)
        out = F.interpolate(out[:, None].float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        disp = out.clamp_min(0).cpu().numpy().astype(np.float32)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.last_ms = (time.perf_counter() - t0) * 1000
        return disp
