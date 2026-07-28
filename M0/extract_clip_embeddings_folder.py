
import os
import csv
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor
from torch.utils.data import Dataset, DataLoader


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class ImageFolderForEmbeddings(Dataset):
    def __init__(self, image_root, transform):
        self.image_root = image_root
        self.transform = transform

        self.image_paths = []
        for root, _, files in os.walk(image_root):
            for fname in files:
                ext = os.path.splitext(fname.lower())[1]
                if ext in VALID_EXTENSIONS:
                    self.image_paths.append(os.path.join(root, fname))

        self.image_paths = sorted(self.image_paths)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            image = Image.open(path).convert("RGB")
            x = self.transform(image)
            return x, path
        except Exception as e:
            print(f"Skipping corrupted image: {path} | Error: {e}")
            return None, path


def collate_skip_none(batch):
    valid_images = []
    valid_paths = []

    for x, path in batch:
        if x is not None:
            valid_images.append(x)
            valid_paths.append(path)

    if len(valid_images) == 0:
        return None, []

    return torch.stack(valid_images, dim=0), valid_paths


class CLIPImagePreprocess:
    """
    CLIP preprocessing wrapper.

    Uses the HuggingFace CLIPImageProcessor belonging to the same checkpoint.
    This avoids manually hard-coding resize, crop, mean, and std values.

    Input:
        PIL RGB image

    Output:
        pixel_values tensor [3, H, W]
    """

    def __init__(self, hf_model_id: str):
        self.processor = CLIPImageProcessor.from_pretrained(hf_model_id)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        pixel_values = self.processor(
            images=image,
            return_tensors="pt",
        )["pixel_values"]

        return pixel_values.squeeze(0)


class CLIPEmbeddingModel(nn.Module):
    """
    CLIP image embedding wrapper.

    Input:
        pre-processed CLIP image tensor [B, 3, H, W]

    Output:
        projected CLIP image embedding [B, D]

    Uses HuggingFace transformers.CLIPVisionModelWithProjection.

    If normalize_embedding=True, the output is L2-normalised and ready for:
        - cosine similarity
        - nearest-prototype matching
        - clustering
        - retrieval
        - open-set threshold calibration
    """

    def __init__(self, hf_model_id: str, normalize_embedding: bool = True):
        super().__init__()
        self.clip_vision = CLIPVisionModelWithProjection.from_pretrained(hf_model_id)
        self.normalize_embedding = normalize_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.clip_vision(pixel_values=x)

        # Projected CLIP image embedding: [B, projection_dim]
        z = outputs.image_embeds

        if self.normalize_embedding:
            z = torch.nn.functional.normalize(z, p=2, dim=1)

        return z


def _safe_torch_load(checkpoint_path: str):
    """
    Compatible checkpoint loading for different PyTorch versions.
    """
    try:
        return torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            checkpoint_path,
            map_location="cpu",
        )


def _infer_normalize_embedding(checkpoint: dict) -> bool:
    """
    Infer whether embeddings should be L2-normalised.

    The CLIP checkpoint-saving code may store either:
        - l2_normalized_embedding: bool
        - output: string description
    """
    if "l2_normalized_embedding" in checkpoint:
        return bool(checkpoint["l2_normalized_embedding"])

    output_desc = str(checkpoint.get("output", "")).lower()

    if "raw" in output_desc and "normalized" not in output_desc:
        return False

    return True


def _load_state_dict_flexible(model: nn.Module, state_dict: dict):
    """
    Load state_dict robustly.

    Supports checkpoints saved from:
        1. CLIPEmbeddingModel wrapper:
            keys start with 'clip_vision.'

        2. raw CLIPVisionModelWithProjection:
            keys do not start with 'clip_vision.'

        3. DataParallel/DDP-style checkpoints:
            keys may start with 'module.'
    """
    cleaned_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned_state_dict[k] = v

    try:
        model.load_state_dict(cleaned_state_dict)
        return
    except RuntimeError as first_error:
        # If checkpoint was saved directly from CLIPVisionModelWithProjection,
        # prefix keys so they match CLIPEmbeddingModel.clip_vision.
        if not any(k.startswith("clip_vision.") for k in cleaned_state_dict):
            prefixed_state_dict = {
                f"clip_vision.{k}": v
                for k, v in cleaned_state_dict.items()
            }
            model.load_state_dict(prefixed_state_dict)
            return

        raise first_error


def load_clip_model(checkpoint_path: str, device: str):
    checkpoint = _safe_torch_load(checkpoint_path)

    hf_model_id = checkpoint["hf_model_id"]
    embedding_dim = checkpoint.get("embedding_dim", None)
    normalize_embedding = _infer_normalize_embedding(checkpoint)

    print(f"Loading CLIP from checkpoint: {checkpoint_path}")
    print(f"HuggingFace model: {hf_model_id}")

    model = CLIPEmbeddingModel(
        hf_model_id=hf_model_id,
        normalize_embedding=normalize_embedding,
    )

    _load_state_dict_flexible(
        model=model,
        state_dict=checkpoint["state_dict"],
    )

    model.to(device)
    model.eval()

    # Get model metadata directly from the loaded CLIP vision config.
    config = model.clip_vision.config

    if embedding_dim is None:
        embedding_dim = int(config.projection_dim)

    input_size = config.image_size
    patch_size = config.patch_size
    vision_hidden_dim = config.hidden_size

    print(f"Embedding dim: {embedding_dim}")
    print(f"Vision hidden dim: {vision_hidden_dim}")
    print(f"Input size: {input_size}")
    print(f"Patch size: {patch_size}")
    print(f"L2-normalised output: {normalize_embedding}")

    preprocess = CLIPImagePreprocess(hf_model_id=hf_model_id)

    return model, preprocess, embedding_dim, hf_model_id


@torch.no_grad()
def extract_folder_clip_embeddings(
    image_root: str,
    checkpoint_path: str,
    output_pt_path: str,
    output_csv_path: str,
    batch_size: int = 64,
    num_workers: int = 4,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model, preprocess, embedding_dim, hf_model_id = load_clip_model(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    dataset = ImageFolderForEmbeddings(
        image_root=image_root,
        transform=preprocess,
    )

    if len(dataset) == 0:
        raise ValueError(
            f"No valid images found in '{image_root}'. "
            f"Supported extensions: {VALID_EXTENSIONS}"
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_skip_none,
        pin_memory=(device == "cuda"),
    )

    all_embeddings = []
    all_paths = []

    for images, paths in tqdm(loader, desc="Extracting CLIP embeddings"):
        if images is None:
            continue

        images = images.to(device, non_blocking=True)
        embeddings = model(images)

        all_embeddings.append(embeddings.cpu())
        all_paths.extend(paths)

    if not all_embeddings:
        raise RuntimeError(
            "All images were skipped because they were corrupted or unreadable. "
            "No embeddings extracted."
        )

    all_embeddings = torch.cat(all_embeddings, dim=0)

    os.makedirs(os.path.dirname(output_pt_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)

    torch.save(
        {
            "model_id": "CLIP",
            "model_name": "CLIP image encoder with projection head",
            "hf_model_id": hf_model_id,
            "embedding_dim": embedding_dim,
            "embedding_type": (
                "projected CLIP image embedding, L2-normalised"
                if model.normalize_embedding
                else "projected CLIP image embedding, raw"
            ),
            "image_paths": all_paths,
            "embeddings": all_embeddings,
        },
        output_pt_path,
    )

    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image_path"])
        for idx, path in enumerate(all_paths):
            writer.writerow([idx, path])

    print("Saved CLIP embeddings:")
    print(output_pt_path)
    print("Saved image path index:")
    print(output_csv_path)
    print("Embedding matrix shape:", all_embeddings.shape)


if __name__ == "__main__":
    extract_folder_clip_embeddings(
        image_root="/gpu_das_hdd/reshma/Mollusc/Public_dataset",

        # Use the checkpoint created by your CLIP checkpoint-saving script.
        checkpoint_path="saved_models/clip_vit_base_patch32/clip_vit_base_patch32_embedding.pt",

        output_pt_path="embedding_final/clip_mollusc_public_embeddings.pt",
        output_csv_path="embedding_final/clip_mollusc_public_image_index.csv",

        batch_size=64,
        num_workers=4,
    )