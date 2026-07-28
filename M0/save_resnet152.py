import os
import json
import torch
import torch.nn as nn
from torchvision.models import resnet152, ResNet152_Weights


def build_m0_imagenet_resnet152(
    freeze: bool = True,
    normalize_embedding: bool = True,
):
    """
    M0 baseline:
    ImageNet-supervised ResNet-152 from torchvision.

    The classification head (fc) is replaced by Identity, so the model outputs
    a 2048-dimensional global average-pooled embedding instead of 1000 ImageNet logits.
    """

    weights = ResNet152_Weights.IMAGENET1K_V2

    model = resnet152(weights=weights)

    # Remove ImageNet classification head.
    # Original output: 1000 ImageNet classes
    # New output: 2048-dimensional global average-pooled embedding
    model.fc = nn.Identity()

    if freeze:
        for param in model.parameters():
            param.requires_grad = False

    model.eval()

    return model, weights


class L2NormalizedEmbeddingModel(nn.Module):
    """
    Wrapper around ResNet-152 embedding model.

    Input:
        image tensor: [B, 3, 224, 224]

    Output:
        embedding tensor: [B, 2048]

    If normalize_embedding=True, output is L2-normalized and ready for
    cosine similarity, nearest-prototype matching, clustering, and retrieval.
    """

    def __init__(self, backbone: nn.Module, normalize_embedding: bool = True):
        super().__init__()
        self.backbone = backbone
        self.normalize_embedding = normalize_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)

        if self.normalize_embedding:
            z = torch.nn.functional.normalize(z, p=2, dim=1)

        return z


def save_m0_resnet152_checkpoint(
    output_dir: str = "saved_models/m0_imagenet_resnet152",
    normalize_embedding: bool = True,
):
    os.makedirs(output_dir, exist_ok=True)

    backbone, weights = build_m0_imagenet_resnet152(
        freeze=True,
        normalize_embedding=normalize_embedding,
    )

    model = L2NormalizedEmbeddingModel(
        backbone=backbone,
        normalize_embedding=normalize_embedding,
    )

    checkpoint_path = os.path.join(output_dir, "m0_imagenet_resnet152_embedding.pt")
    config_path = os.path.join(output_dir, "m0_imagenet_resnet152_config.json")

    checkpoint = {
        "model_name": "M0_ImageNet_Supervised_ResNet152",
        "architecture": "torchvision.models.resnet152",
        "weights": "ResNet152_Weights.IMAGENET1K_V2",
        "embedding_dim": 2048,
        "classification_head": "removed",
        "output": "L2-normalized embedding" if normalize_embedding else "raw embedding",
        "state_dict": model.state_dict(),
    }

    torch.save(checkpoint, checkpoint_path)

    config = {
        "model_id": "M0",
        "model_name": "ImageNet-supervised ResNet-152",
        "library": "torchvision",
        "weights": "ResNet152_Weights.IMAGENET1K_V2",
        "input_size": 224,
        "embedding_dim": 2048,
        "frozen": True,
        "classification_head_removed": True,
        "l2_normalized_embedding": normalize_embedding,
        "recommended_use": [
            "baseline embedding extraction",
            "nearest-prototype species/genus/family assignment",
            "clustering",
            "retrieval",
            "open-set threshold calibration",
        ],
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print("Saved M0 ResNet-152 checkpoint:")
    print(checkpoint_path)
    print("Saved config:")
    print(config_path)


if __name__ == "__main__":
    save_m0_resnet152_checkpoint(
        output_dir="saved_models/m0_imagenet_resnet152",
        normalize_embedding=True,
    )
