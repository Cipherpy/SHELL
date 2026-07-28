import os
import csv
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from transformers import Dinov2Model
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


class DINOv2EmbeddingModel(nn.Module):
    """
    DINOv2 wrapper: accepts a pre-processed image tensor [B, 3, 224, 224]
    and returns the L2-normalised CLS-token embedding [B, D].
    Uses HuggingFace transformers.Dinov2Model — no xformers dependency.
    """

    def __init__(self, hf_model_id: str, normalize_embedding: bool = True):
        super().__init__()
        self.dinov2 = Dinov2Model.from_pretrained(hf_model_id)
        self.normalize_embedding = normalize_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.dinov2(pixel_values=x)
        z = outputs.last_hidden_state[:, 0, :]  # CLS token
        if self.normalize_embedding:
            z = torch.nn.functional.normalize(z, p=2, dim=1)
        return z


def load_dinov2_model(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    hf_model_id = checkpoint["hf_model_id"]
    embedding_dim = checkpoint["embedding_dim"]

    print(f"Loading DINOv2 from checkpoint: {checkpoint_path}")
    print(f"HuggingFace model: {hf_model_id}  |  embedding dim: {embedding_dim}")

    model = DINOv2EmbeddingModel(
        hf_model_id=hf_model_id,
        normalize_embedding=True,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return model, preprocess, embedding_dim


@torch.no_grad()
def extract_folder_embeddings(
    image_root: str,
    checkpoint_path: str,
    output_pt_path: str,
    output_csv_path: str,
    batch_size: int = 64,
    num_workers: int = 4,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model, preprocess, embedding_dim = load_dinov2_model(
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

    for images, paths in tqdm(loader, desc="Extracting DINOv2 embeddings"):
        if images is None:
            continue

        images = images.to(device)
        embeddings = model(images)

        all_embeddings.append(embeddings.cpu())
        all_paths.extend(paths)

    if not all_embeddings:
        raise RuntimeError(
            "All images were skipped (corrupted or unreadable). No embeddings extracted."
        )

    all_embeddings = torch.cat(all_embeddings, dim=0)

    os.makedirs(os.path.dirname(output_pt_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    torch.save(
        {
            "model_id": "DINOv2",
            "model_name": "DINOv2 self-supervised ViT (HuggingFace)",
            "embedding_dim": embedding_dim,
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

    print("Saved embeddings:")
    print(output_pt_path)
    print("Saved image path index:")
    print(output_csv_path)
    print("Embedding matrix shape:", all_embeddings.shape)


if __name__ == "__main__":
    extract_folder_embeddings(
        image_root="/gpu_das_hdd/reshma/Mollusc/Public_dataset",
        checkpoint_path="saved_models/dinov2_base/dinov2_base_embedding.pt",
        output_pt_path="embedding_final/dinov2_mollusc_public_embeddings.pt",
        output_csv_path="embedding_final/dinov2_mollusc_public_image_index.csv",
        batch_size=64,
        num_workers=4,
    )
