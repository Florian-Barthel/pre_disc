from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from quality_estimator import DEFAULT_MAX_QUALITY, QualityEstimator

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_IMAGE_DIR = Path("/Users/barthel/Documents/FFHQ")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_image_paths(image_dir: Path) -> list[Path]:
    image_paths = sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No image files found under {image_dir}")
    return image_paths


def split_image_paths(
    image_paths: list[Path],
    train_split: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    shuffled_paths = list(image_paths)
    random.Random(seed).shuffle(shuffled_paths)
    split_index = max(1, min(len(shuffled_paths) - 1, int(len(shuffled_paths) * train_split)))
    return shuffled_paths[:split_index], shuffled_paths[split_index:]


def odd_kernel_size(value: float, minimum: int = 3, maximum: int = 31) -> int:
    kernel = int(round(value))
    kernel = max(minimum, min(maximum, kernel))
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def generate_structure_noise(shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    _, height, width = shape
    low_h = max(4, height // 16)
    low_w = max(4, width // 16)
    noise = torch.rand(1, 3, low_h, low_w, device=device)
    noise = torch.nn.functional.interpolate(
        noise,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return noise.squeeze(0)


def apply_cutout(image: torch.Tensor, strength: float) -> torch.Tensor:
    if strength <= 0.35:
        return image

    _, height, width = image.shape
    max_boxes = max(1, int(round(4 * strength)))
    result = image.clone()
    for _ in range(max_boxes):
        box_h = max(8, int(height * random.uniform(0.05, 0.2) * strength))
        box_w = max(8, int(width * random.uniform(0.05, 0.2) * strength))
        top = random.randint(0, max(0, height - box_h))
        left = random.randint(0, max(0, width - box_w))
        patch = torch.rand(3, box_h, box_w, dtype=result.dtype, device=result.device)
        result[:, top : top + box_h, left : left + box_w] = patch
    return result


def degrade_image(
    image: torch.Tensor,
    quality_level: int,
    max_quality: int,
) -> torch.Tensor:
    if quality_level >= max_quality:
        return image

    quality_ratio = quality_level / max_quality
    strength = 1.0 - quality_ratio
    degraded = image.clone()
    _, height, width = degraded.shape

    downsample_ratio = 0.08 + 0.92 * (quality_ratio**1.8)
    target_height = max(8, int(round(height * downsample_ratio)))
    target_width = max(8, int(round(width * downsample_ratio)))
    degraded = torch.nn.functional.interpolate(
        degraded.unsqueeze(0),
        size=(target_height, target_width),
        mode="bilinear",
        align_corners=False,
    )
    degraded = torch.nn.functional.interpolate(
        degraded,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)

    blur_sigma = 0.2 + 7.0 * (strength**1.4)
    blur_kernel = odd_kernel_size(blur_sigma * 4 + 1)
    degraded = TF.gaussian_blur(degraded, kernel_size=blur_kernel, sigma=blur_sigma)

    grayscale = degraded.mean(dim=0, keepdim=True).repeat(3, 1, 1)
    saturation_mix = 0.55 * strength
    degraded = degraded * (1.0 - saturation_mix) + grayscale * saturation_mix

    contrast = max(0.15, 1.0 - 0.75 * strength)
    degraded = TF.adjust_contrast(degraded, contrast)

    brightness = max(0.35, 1.0 - 0.45 * strength + random.uniform(-0.08, 0.08) * strength)
    degraded = TF.adjust_brightness(degraded, brightness)

    noise_std = 0.02 + 0.35 * (strength**1.6)
    degraded = degraded + torch.randn_like(degraded) * noise_std

    structure_mix = 0.75 * (strength**2.2)
    if structure_mix > 0:
        structure = generate_structure_noise(tuple(degraded.shape), degraded.device).to(degraded.dtype)
        degraded = degraded * (1.0 - structure_mix) + structure * structure_mix

    degraded = apply_cutout(degraded, strength)
    return degraded.clamp(0.0, 1.0)


class QualityDataset(Dataset):
    def __init__(
        self,
        image_paths: list[Path],
        image_size: int,
        max_quality: int,
        deterministic: bool,
        base_seed: int,
    ) -> None:
        self.image_paths = image_paths
        self.image_size = image_size
        self.max_quality = max_quality
        self.deterministic = deterministic
        self.base_seed = base_seed

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        random_state = None
        torch_state = None
        if self.deterministic:
            random_state = random.getstate()
            torch_state = torch.random.get_rng_state()
            random.seed(self.base_seed + index)
            torch.manual_seed(self.base_seed + index)

        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = TF.to_tensor(TF.resize(image, [self.image_size, self.image_size]))

        quality_level = random.randint(0, self.max_quality)
        degraded = degrade_image(tensor, quality_level, self.max_quality)
        target = torch.tensor(float(quality_level), dtype=torch.float32)

        if random_state is not None and torch_state is not None:
            random.setstate(random_state)
            torch.random.set_rng_state(torch_state)

        return degraded, target


@dataclass
class EvalMetrics:
    loss: float
    mae: float


@torch.no_grad()
def evaluate(
    model: QualityEstimator,
    dataloader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> EvalMetrics:
    model.eval()
    total_loss = 0.0
    total_absolute_error = 0.0
    total_examples = 0

    for images, quality_targets in dataloader:
        images = images.to(device, non_blocking=True)
        quality_targets = quality_targets.to(device, non_blocking=True)
        predictions = model(images)
        loss = loss_fn(predictions, quality_targets)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_absolute_error += (predictions - quality_targets).abs().sum().item()
        total_examples += batch_size

    return EvalMetrics(
        loss=total_loss / total_examples,
        mae=total_absolute_error / total_examples,
    )


@torch.no_grad()
def save_quality_ladder(
    model: QualityEstimator,
    reference_batch: torch.Tensor,
    device: torch.device,
    output_path: Path,
    max_quality: int,
) -> None:
    model.eval()
    levels = [0, max_quality // 4, max_quality // 2, (3 * max_quality) // 4, max_quality]
    figure, axes = plt.subplots(len(reference_batch), len(levels), figsize=(3 * len(levels), 3 * len(reference_batch)))

    if len(reference_batch) == 1:
        axes = [axes]

    for row, image in enumerate(reference_batch):
        for col, level in enumerate(levels):
            degraded = degrade_image(image, level, max_quality).unsqueeze(0).to(device)
            prediction = model(degraded).item()
            axis = axes[row][col]
            axis.imshow(degraded.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1).numpy())
            axis.set_title(f"target={level}\npred={prediction:.1f}")
            axis.axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def load_reference_batch(image_paths: list[Path], image_size: int, count: int) -> torch.Tensor:
    references: list[torch.Tensor] = []
    for image_path in image_paths[:count]:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = TF.to_tensor(TF.resize(image, [image_size, image_size]))
        references.append(tensor)
    return torch.stack(references)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a synthetic quality estimator for images.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on images used.")
    parser.add_argument("--train-split", type=float, default=0.98)
    parser.add_argument("--max-quality", type=int, default=int(DEFAULT_MAX_QUALITY))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/quality_estimator"))
    parser.add_argument("--preview-every", type=int, default=1)
    return parser.parse_args()


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_image_paths(args.image_dir)
    if args.limit is not None:
        image_paths = image_paths[: args.limit]
    if len(image_paths) < 2:
        raise ValueError("Need at least 2 images to create train/validation splits.")

    train_paths, val_paths = split_image_paths(image_paths, args.train_split, args.seed)
    train_dataset = QualityDataset(
        image_paths=train_paths,
        image_size=args.image_size,
        max_quality=args.max_quality,
        deterministic=False,
        base_seed=args.seed,
    )
    val_dataset = QualityDataset(
        image_paths=val_paths,
        image_size=args.image_size,
        max_quality=args.max_quality,
        deterministic=True,
        base_seed=args.seed + 10_000,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    device = select_device()
    model = QualityEstimator(max_quality=args.max_quality).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.SmoothL1Loss(beta=2.0)

    reference_batch = load_reference_batch(train_paths, args.image_size, min(3, len(train_paths)))

    print(f"Training quality estimator on {len(train_paths)} train images and {len(val_paths)} val images")
    print(f"Using device: {device}")

    best_val_mae = math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen_examples = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, quality_targets in progress:
            images = images.to(device, non_blocking=True)
            quality_targets = quality_targets.to(device, non_blocking=True)
            predictions = model(images)
            loss = loss_fn(predictions, quality_targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            seen_examples += batch_size
            progress.set_postfix(train_loss=f"{running_loss / seen_examples:.4f}")

        train_loss = running_loss / seen_examples
        val_metrics = evaluate(model, val_loader, device, loss_fn)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_loss={val_metrics.loss:.4f} val_mae={val_metrics.mae:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": {
                "image_size": args.image_size,
                "max_quality": args.max_quality,
            },
            "args": vars(args),
        }
        torch.save(checkpoint, args.output_dir / f"epoch_{epoch:03d}.pt")

        if val_metrics.mae < best_val_mae:
            best_val_mae = val_metrics.mae
            torch.save(checkpoint, args.output_dir / "best.pt")

        if args.preview_every > 0 and epoch % args.preview_every == 0:
            save_quality_ladder(
                model,
                reference_batch,
                device,
                args.output_dir / f"quality_ladder_epoch_{epoch:03d}.png",
                args.max_quality,
            )


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
