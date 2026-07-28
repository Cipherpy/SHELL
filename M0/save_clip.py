import os
import json
import torch
import torch.nn as nn
from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor


# HuggingFace model IDs and their projected CLIP image embedding dimensions.
# These are OpenAI CLIP checkpoints available through HuggingFace.
CLIP_HF_MODELS = {
    "clip-vit-base-patch32":     ("openai/clip-vit-base-patch32",     512),
    "clip-vit-base-patch16":     ("openai/clip-vit-base-patch16",     512),
    "clip-vit-large-patch14":    ("openai/clip-vit-large-patch14",    768),
    "clip-vit-large-patch14-336": ("openai/clip-vit-large-patch14-336", 768),
}


class CLIPEmbeddingModel(nn.Module):
    """
    CLIP image-embedding wrapper that matches the M0 / DINOv2 extraction interface:

        Input:  pre-processed image tensor  [B, 3, H, W]
        Output: projected image embedding   [B, D]

    Uses HuggingFace transformers.CLIPVisionModelWithProjection, i.e. only the
    CLIP vision encoder plus visual projection head.

    The output is the projected CLIP image embedding, not the raw CLS/pooled
    vision hidden state.

    If normalize_embedding=True, the output is L2-normalized and ready for
    cosine similarity, nearest-prototype matching, clustering, retrieval, and
    open-set threshold calibration.
    """

    def __init__(self, hf_model_id: str, normalize_embedding: bool = True):
        super().__init__()
        self.clip_vision = CLIPVisionModelWithProjection.from_pretrained(hf_model_id)
        self.normalize_embedding = normalize_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # HuggingFace CLIP vision models expect keyword arg pixel_values.
        outputs = self.clip_vision(pixel_values=x)

        # Projected CLIP image embedding: shape [B, projection_dim]
        z = outputs.image_embeds

        if self.normalize_embedding:
            z = torch.nn.functional.normalize(z, p=2, dim=1)

        return z


def _json_safe(value):
    """
    Convert small HuggingFace config/processor objects into JSON-safe values.
    """
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_clip_model(
    variant: str = "clip-vit-base-patch32",
    freeze: bool = True,
    normalize_embedding: bool = True,
):
    """
    Load CLIP image encoder from HuggingFace and wrap it in CLIPEmbeddingModel.

    Variants:
        clip-vit-base-patch32      -> 512-dim projected image embedding, 224 input
        clip-vit-base-patch16      -> 512-dim projected image embedding, 224 input
        clip-vit-large-patch14     -> 768-dim projected image embedding, 224 input
        clip-vit-large-patch14-336 -> 768-dim projected image embedding, 336 input

    Note:
        The 336 variant expects 336x336 CLIP-preprocessed inputs.
        The others expect 224x224 CLIP-preprocessed inputs.
    """
    if variant not in CLIP_HF_MODELS:
        raise ValueError(
            f"Unknown variant '{variant}'. Choose from: {list(CLIP_HF_MODELS)}"
        )

    hf_model_id, expected_embedding_dim = CLIP_HF_MODELS[variant]

    print(f"Loading {hf_model_id} from HuggingFace...")
    model = CLIPEmbeddingModel(
        hf_model_id=hf_model_id,
        normalize_embedding=normalize_embedding,
    )

    cfg = model.clip_vision.config

    embedding_dim = int(cfg.projection_dim)
    vision_hidden_dim = int(cfg.hidden_size)
    input_size = cfg.image_size
    patch_size = cfg.patch_size

    if embedding_dim != expected_embedding_dim:
        raise RuntimeError(
            f"Unexpected embedding dim for {hf_model_id}: "
            f"expected {expected_embedding_dim}, got {embedding_dim}"
        )

    if freeze:
        for param in model.parameters():
            param.requires_grad = False

    model.eval()

    metadata = {
        "embedding_dim": embedding_dim,
        "vision_hidden_dim": vision_hidden_dim,
        "input_size": input_size,
        "patch_size": patch_size,
    }

    return model, metadata, hf_model_id


def save_clip_checkpoint(
    variant: str = "clip-vit-base-patch32",
    output_dir: str = "saved_models/clip_vit_base_patch32",
    normalize_embedding: bool = True,
):
    os.makedirs(output_dir, exist_ok=True)

    model, metadata, hf_model_id = build_clip_model(
        variant=variant,
        freeze=True,
        normalize_embedding=normalize_embedding,
    )

    embedding_dim = metadata["embedding_dim"]
    vision_hidden_dim = metadata["vision_hidden_dim"]
    input_size = metadata["input_size"]
    patch_size = metadata["patch_size"]

    # Load processor only to record the exact preprocessing expected by this CLIP checkpoint.
    processor = CLIPImageProcessor.from_pretrained(hf_model_id)

    checkpoint_filename = f"{variant.replace('-', '_')}_embedding.pt"
    config_filename = f"{variant.replace('-', '_')}_config.json"

    checkpoint_path = os.path.join(output_dir, checkpoint_filename)
    config_path = os.path.join(output_dir, config_filename)

    checkpoint = {
        "model_name": f"CLIP_{variant}",
        "hf_model_id": hf_model_id,
        "architecture": (
            "CLIPEmbeddingModel "
            "(transformers.CLIPVisionModelWithProjection)"
        ),
        "weights": "pretrained=True (OpenAI CLIP contrastive image-text pretraining)",
        "embedding_dim": embedding_dim,
        "vision_hidden_dim": vision_hidden_dim,
        "input_size": input_size,
        "patch_size": patch_size,
        "embedding_type": "projected CLIP image embedding",
        "output": (
            "L2-normalized projected image embedding"
            if normalize_embedding
            else "raw projected image embedding"
        ),
        "state_dict": model.state_dict(),
    }

    torch.save(checkpoint, checkpoint_path)

    config = {
        "model_id": "CLIP",
        "variant": variant,
        "hf_model_id": hf_model_id,
        "training": "contrastive image-text pretraining",
        "input_size": input_size,
        "embedding_dim": embedding_dim,
        "vision_hidden_dim": vision_hidden_dim,
        "patch_size": patch_size,
        "frozen": True,
        "l2_normalized_embedding": normalize_embedding,
        "embedding_type": "projected image embedding from CLIP visual projection head",
        "text_encoder_included": False,
        "preprocessing": {
            "processor": "transformers.CLIPImageProcessor.from_pretrained(hf_model_id)",
            "do_resize": _json_safe(getattr(processor, "do_resize", None)),
            "size": _json_safe(getattr(processor, "size", None)),
            "do_center_crop": _json_safe(getattr(processor, "do_center_crop", None)),
            "crop_size": _json_safe(getattr(processor, "crop_size", None)),
            "do_rescale": _json_safe(getattr(processor, "do_rescale", None)),
            "rescale_factor": _json_safe(getattr(processor, "rescale_factor", None)),
            "do_normalize": _json_safe(getattr(processor, "do_normalize", None)),
            "mean": _json_safe(getattr(processor, "image_mean", None)),
            "std": _json_safe(getattr(processor, "image_std", None)),
            "resample": _json_safe(getattr(processor, "resample", None)),
        },
        "recommended_use": [
            "multimodal baseline for image representation",
            "image-text retrieval when paired with CLIP text embeddings",
            "zero-shot prompt-based classification with a matching CLIP text encoder",
            "nearest-prototype species/genus/family assignment",
            "clustering",
            "retrieval",
            "open-set threshold calibration",
        ],
        "notes": [
            "This checkpoint saves only the image encoder plus projection head.",
            "For zero-shot text prompts, also load the matching CLIP text encoder or full CLIPModel.",
            "Use CLIP preprocessing, not ImageNet/DINOv2 preprocessing.",
        ],
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print("Saved CLIP checkpoint:")
    print(checkpoint_path)
    print("Saved config:")
    print(config_path)
    print(f"Embedding dim: {embedding_dim}")
    print(f"Input size: {input_size}")
    print(f"Patch size: {patch_size}")


if __name__ == "__main__":
    save_clip_checkpoint(
        variant="clip-vit-base-patch32",
        output_dir="saved_models/clip_vit_base_patch32",
        normalize_embedding=True,
    )