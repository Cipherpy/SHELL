import os
import json
import torch
import torch.nn as nn
from transformers import Dinov2Model


# HuggingFace model IDs and their CLS-token embedding dimensions.
DINOV2_HF_MODELS = {
    "dinov2-small": ("facebook/dinov2-small",  384),
    "dinov2-base":  ("facebook/dinov2-base",   768),
    "dinov2-large": ("facebook/dinov2-large", 1024),
    "dinov2-giant": ("facebook/dinov2-giant", 1536),
}


class DINOv2EmbeddingModel(nn.Module):
    """
    DINOv2 wrapper that matches the M0 extraction interface:

        Input:  pre-processed image tensor  [B, 3, 224, 224]
        Output: CLS-token embedding tensor  [B, D]

    Uses the HuggingFace transformers Dinov2Model to avoid the
    xformers dependency that breaks torch.hub DINOv2 on PyTorch >= 2.6.

    If normalize_embedding=True the output is L2-normalised and ready for
    cosine similarity, nearest-prototype matching, clustering, and retrieval.
    """

    def __init__(self, hf_model_id: str, normalize_embedding: bool = True):
        super().__init__()
        self.dinov2 = Dinov2Model.from_pretrained(hf_model_id)
        self.normalize_embedding = normalize_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # HuggingFace Dinov2Model expects keyword arg pixel_values.
        outputs = self.dinov2(pixel_values=x)
        z = outputs.last_hidden_state[:, 0, :]  # CLS token

        if self.normalize_embedding:
            z = torch.nn.functional.normalize(z, p=2, dim=1)

        return z


def build_dinov2_model(
    variant: str = "dinov2-base",
    freeze: bool = True,
    normalize_embedding: bool = True,
):
    """
    Load DINOv2 from HuggingFace and wrap it in DINOv2EmbeddingModel.

    Variants:
        dinov2-small  ->  384-dim
        dinov2-base   ->  768-dim  (default, matches M0 embedding size)
        dinov2-large  -> 1024-dim
        dinov2-giant  -> 1536-dim
    """
    if variant not in DINOV2_HF_MODELS:
        raise ValueError(
            f"Unknown variant '{variant}'. Choose from: {list(DINOV2_HF_MODELS)}"
        )

    hf_model_id, embedding_dim = DINOV2_HF_MODELS[variant]

    print(f"Loading {hf_model_id} from HuggingFace...")
    model = DINOv2EmbeddingModel(
        hf_model_id=hf_model_id,
        normalize_embedding=normalize_embedding,
    )

    if freeze:
        for param in model.parameters():
            param.requires_grad = False

    model.eval()

    return model, embedding_dim, hf_model_id


def save_dinov2_checkpoint(
    variant: str = "dinov2-base",
    output_dir: str = "saved_models/dinov2_base",
    normalize_embedding: bool = True,
):
    os.makedirs(output_dir, exist_ok=True)

    model, embedding_dim, hf_model_id = build_dinov2_model(
        variant=variant,
        freeze=True,
        normalize_embedding=normalize_embedding,
    )

    checkpoint_filename = f"{variant.replace('-', '_')}_embedding.pt"
    config_filename = f"{variant.replace('-', '_')}_config.json"

    checkpoint_path = os.path.join(output_dir, checkpoint_filename)
    config_path = os.path.join(output_dir, config_filename)

    checkpoint = {
        "model_name": f"DINOv2_{variant}",
        "hf_model_id": hf_model_id,
        "architecture": "DINOv2EmbeddingModel (transformers.Dinov2Model)",
        "weights": "pretrained=True (DINOv2 self-supervised, LVD-142M)",
        "embedding_dim": embedding_dim,
        "output": "L2-normalized CLS token" if normalize_embedding else "raw CLS token",
        "state_dict": model.state_dict(),
    }

    torch.save(checkpoint, checkpoint_path)

    config = {
        "model_id": "DINOv2",
        "variant": variant,
        "hf_model_id": hf_model_id,
        "training": "self-supervised (DINO + iBOT + KoLeo on LVD-142M)",
        "input_size": 224,
        "embedding_dim": embedding_dim,
        "patch_size": 14,
        "frozen": True,
        "l2_normalized_embedding": normalize_embedding,
        "preprocessing": {
            "resize": 256,
            "crop": 224,
            "interpolation": "bicubic",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "recommended_use": [
            "stronger baseline than M0 (supervised ImageNet ViT-B/16)",
            "nearest-prototype species/genus/family assignment",
            "clustering",
            "retrieval",
            "open-set threshold calibration",
        ],
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print(f"Saved DINOv2 checkpoint:")
    print(checkpoint_path)
    print("Saved config:")
    print(config_path)
    print(f"Embedding dim: {embedding_dim}")


if __name__ == "__main__":
    save_dinov2_checkpoint(
        variant="dinov2-base",
        output_dir="saved_models/dinov2_base",
        normalize_embedding=True,
    )
