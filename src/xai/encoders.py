"""
Frozen image encoders available to the S2 head (DR-016 CLIP; DR-039 RAD-DINO-MAIRA-2).

Each entry names the cached patch-token file (results/features/), the head checkpoint (checkpoints/), and
the tag appended to result files. "clip" keeps the original file names, so v1 results are unchanged.
"""

from typing import Dict

ENCODERS: Dict[str, Dict[str, str]] = {
    "clip": {"tokens": "clip_patch_tokens.f16.npy", "pooled": "clip_pooled.npy", "checkpoint": "xai_head.pt",
             "tag": "", "description": "LLaVA-Med CLIP ViT-L/14-336 vision tower, layer -2 (24x24)"},
    "raddino": {"tokens": "raddino_patch_tokens.f16.npy", "pooled": "raddino_pooled.npy",
                "checkpoint": "xai_head_raddino.pt", "tag": "raddino",
                "description": "microsoft/rad-dino-maira-2 (MAIRA-2 encoder), final layer (37x37)"},
}


def tagged(name: str, encoder: str) -> str:
    """'localization_test' -> 'localization_test_raddino' for non-default encoders."""
    tag = ENCODERS[encoder]["tag"]
    return f"{name}_{tag}" if tag else name


def load_encoder(encoder: str, ecfg: Dict):
    """Instantiate the frozen encoder for on-the-fly feature extraction (external images)."""
    if encoder == "clip":
        from src.models.vision_encoder import LlavaMedVisionEncoder
        return LlavaMedVisionEncoder(ecfg["vlm"]["model_id"])
    if encoder == "raddino":
        from src.models.rad_dino import RadDinoEncoder
        return RadDinoEncoder()
    raise ValueError(f"unknown encoder {encoder!r}")
