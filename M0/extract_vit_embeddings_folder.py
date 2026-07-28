import os
import csv
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torch.utils.data import Dataset, DataLoader


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",".JPG",".JPEG",".PNG",".BMP",".WEBP",".TIF", ".TIFF"}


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


class L2NormalizedEmbeddingModel(nn.Module):
    def __init__(self, backbone: nn.Module, normalize_embedding: bool = True):
        super().__init__()
        self.backbone = backbone
        self.normalize_embedding = normalize_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)

        if self.normalize_embedding:
            z = torch.nn.functional.normalize(z, p=2, dim=1)

        return z


def load_m0_model(
    checkpoint_path: str,
    device: str,
):
    weights = ViT_B_16_Weights.IMAGENET1K_V1

    backbone = vit_b_16(weights=None)
    backbone.heads = nn.Identity()

    model = L2NormalizedEmbeddingModel(
        backbone=backbone,
        normalize_embedding=True,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])

    model.to(device)
    model.eval()

    preprocess = weights.transforms()

    return model, preprocess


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

    model, preprocess = load_m0_model(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    dataset = ImageFolderForEmbeddings(
        image_root=image_root,
        transform=preprocess,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_skip_none,
        pin_memory=True if device == "cuda" else False,
    )

    if len(dataset) == 0:
        raise ValueError(
            f"No valid images found in '{image_root}'. "
            f"Supported extensions: {VALID_EXTENSIONS}"
        )

    all_embeddings = []
    all_paths = []

    for images, paths in tqdm(loader, desc="Extracting M0 embeddings"):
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
            "model_id": "M0",
            "model_name": "ImageNet-supervised ViT-B/16",
            "embedding_dim": 768,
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
        checkpoint_path="saved_models/m0_imagenet_vit_b16/m0_imagenet_vit_b16_embedding.pt",
        output_pt_path="embedding_final/vit_mollusc_public_embeddings.pt",
        output_csv_path="embedding_final/vit_mollusc_public_image_index.csv",
        batch_size=64,
        num_workers=4,
    )