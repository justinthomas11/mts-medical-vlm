"""
Frozen RAD-DINO-MAIRA-2 image encoder (DR-039): the chest-specific DINOv2 ViT-B/14 that MAIRA-2 (DR-035)
uses as its vision backbone (microsoft/rad-dino-maira-2, MSRLA research licence; weights are downloaded,
never redistributed or committed).

Images are padded to a square (centred, filled with the encoder's mean grey) before the model's own
processor (resize to 518, centre crop 518), so the 37x37 patch grid shares the padded-square frame of the
anatomy masks and NIH boxes, exactly as for the CLIP encoder (DR-016).

Outputs:
  - patch tokens of the final (layer-normed) layer, shape (B, 1369, 768)
  - pooled embedding: the CLS token of the same layer, shape (B, 768)
"""

import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

from src.models.llava_med import pad_to_square

RAD_DINO_ID = "microsoft/rad-dino-maira-2"
GRID = 37            # 518 / 14
DIM = 768


class RadDinoEncoder(torch.nn.Module):
    def __init__(self, model_id: str = RAD_DINO_ID, device: str = None, dtype: torch.dtype = None):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.float16 if device == "cuda" else torch.float32
        self.device, self.dtype = torch.device(device), dtype
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device, self.dtype).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        mean = self.processor.image_mean
        self.fill = tuple(int(round(m * 255)) for m in mean)

    def preprocess(self, images: List[Image.Image]) -> torch.Tensor:
        squared = [pad_to_square(im, fill=self.fill) for im in images]
        return self.processor(images=squared, return_tensors="pt")["pixel_values"]

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.model(pixel_values=pixel_values.to(self.device, self.dtype))
        h = out.last_hidden_state                       # (B, 1 + 1369, 768), final layernorm applied
        n_extra = h.shape[1] - GRID * GRID              # CLS (+ register tokens, if any)
        if n_extra < 1:
            raise RuntimeError(f"unexpected token count {h.shape[1]} for a {GRID}x{GRID} grid")
        return {"patch_tokens": h[:, n_extra:], "pooled": h[:, 0]}
