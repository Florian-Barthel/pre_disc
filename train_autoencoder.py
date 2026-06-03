from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from quality_estimator import QualityEstimator, compute_stepwise_quality_loss, load_quality_estimator

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_IMAGE_DIR = Path("/Users/barthel/Documents/FFHQ")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ImageDataset(Dataset):
    def __init__(self, image_dir: Path, image_size: int) -> None:
        self.image_paths = sorted(
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise ValueError(f"No image files found under {image_dir}")

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            return self.transform(image.convert("RGB"))


class BasicAutoencoder(nn.Module):
    def __init__(self, image_size: int = 256, latent_dim: int = 256) -> None:
        super().__init__()
        if image_size % 32 != 0:
            raise ValueError("image_size must be divisible by 32 for this model.")

        self.encoded_size = image_size // 32
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        encoded_features = 256 * self.encoded_size * self.encoded_size
        self.to_latent = nn.Linear(encoded_features, latent_dim)
        self.from_latent = nn.Linear(latent_dim, encoded_features)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.to_latent(features.flatten(start_dim=1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        features = self.from_latent(z).view(-1, 256, self.encoded_size, self.encoded_size)
        return self.decoder(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a basic image autoencoder.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on images used.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/basic_autoencoder"))
    parser.add_argument("--plot-every", type=int, default=100)
    parser.add_argument("--quality-estimator-checkpoint", type=Path, default=None)
    parser.add_argument("--quality-loss-weight", type=float, default=0.0)
    parser.add_argument("--quality-step-size", type=float, default=1.0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloader(args: argparse.Namespace) -> DataLoader:
    dataset = ImageDataset(args.image_dir, args.image_size)
    if args.limit is not None:
        dataset.image_paths = dataset.image_paths[: args.limit]
        if not dataset.image_paths:
            raise ValueError("--limit removed all images from the dataset.")

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def save_reconstructions(
    model: BasicAutoencoder,
    batch: torch.Tensor,
    device: torch.device,
    output_path: Path,
    step: int,
    quality_estimator: QualityEstimator | None = None,
) -> None:
    was_training = model.training
    figure = None
    try:
        model.eval()
        batch = batch.to(device)
        reconstructions = model(batch)
        reconstruction_scores = None
        if quality_estimator is not None:
            reconstruction_scores = quality_estimator(reconstructions).cpu()
        reconstructions = reconstructions.cpu()
        originals = batch.cpu()
        num_images = len(originals)
        figure, axes = plt.subplots(num_images, 2, figsize=(6, 3 * num_images))
        figure.suptitle(f"Autoencoder Reconstructions at Step {step}")

        if num_images == 1:
            axes = [axes]

        for row in range(num_images):
            original_axis, reconstruction_axis = axes[row]
            original_axis.imshow(originals[row].permute(1, 2, 0).clamp(0, 1).numpy())
            original_axis.set_title("Original")
            original_axis.axis("off")

            reconstruction_axis.imshow(reconstructions[row].permute(1, 2, 0).clamp(0, 1).numpy())
            if reconstruction_scores is None:
                reconstruction_axis.set_title("Reconstruction")
            else:
                reconstruction_axis.set_title(f"Reconstruction q={reconstruction_scores[row].item():.1f}")
            reconstruction_axis.axis("off")

        figure.tight_layout()
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    finally:
        if figure is not None:
            plt.close(figure)
        if was_training:
            model.train()


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.quality_loss_weight > 0.0 and args.quality_estimator_checkpoint is None:
        raise ValueError("--quality-estimator-checkpoint is required when --quality-loss-weight > 0.")

    dataloader = build_dataloader(args)
    device = select_device()
    model = BasicAutoencoder(image_size=args.image_size, latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    reconstruction_loss_fn = nn.MSELoss()
    quality_estimator = None

    if args.quality_estimator_checkpoint is not None:
        quality_estimator, _ = load_quality_estimator(args.quality_estimator_checkpoint, device)
        print(f"Loaded quality estimator from {args.quality_estimator_checkpoint}")

    sample_batch = next(iter(dataloader))[:8]

    print(f"Training on {len(dataloader.dataset)} images from {args.image_dir}")
    print(f"Using device: {device}")

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen_samples = 0

        progress = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        for images in progress:
            images = images.to(device, non_blocking=True)
            reconstructions = model(images)
            reconstruction_loss = reconstruction_loss_fn(reconstructions, images)
            total_loss = reconstruction_loss

            quality_loss_value = None
            quality_prediction_value = None
            if quality_estimator is not None and args.quality_loss_weight > 0.0:
                quality_loss, predicted_quality, _ = compute_stepwise_quality_loss(
                    quality_estimator,
                    reconstructions,
                    args.quality_step_size,
                )
                total_loss = total_loss + args.quality_loss_weight * quality_loss
                quality_loss_value = quality_loss.item()
                quality_prediction_value = predicted_quality.mean().item()

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            global_step += 1
            running_loss += total_loss.item() * images.size(0)
            seen_samples += images.size(0)
            average_loss = running_loss / seen_samples
            postfix = {
                "loss": f"{average_loss:.6f}",
                "recon": f"{reconstruction_loss.item():.6f}",
            }
            if quality_loss_value is not None and quality_prediction_value is not None:
                postfix["qloss"] = f"{quality_loss_value:.6f}"
                postfix["q"] = f"{quality_prediction_value:.2f}"
            progress.set_postfix(**postfix)

            if args.plot_every > 0 and global_step % args.plot_every == 0:
                save_reconstructions(
                    model,
                    sample_batch,
                    device,
                    args.output_dir / f"recon_step_{global_step:06d}.png",
                    global_step,
                    quality_estimator,
                )

        epoch_loss = running_loss / len(dataloader.dataset)
        print(f"Epoch {epoch}: loss={epoch_loss:.6f}")

        checkpoint_path = args.output_dir / f"epoch_{epoch:03d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args),
            },
            checkpoint_path,
        )
        save_reconstructions(
            model,
            sample_batch,
            device,
            args.output_dir / f"recon_epoch_{epoch:03d}.png",
            global_step,
            quality_estimator,
        )


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
