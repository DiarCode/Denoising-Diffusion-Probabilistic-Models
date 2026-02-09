from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from diffusers import DDIMScheduler, DDPMPipeline
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore
from torchvision.transforms import ToTensor
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

MODEL_ID = "google/ddpm-cifar10-32"


@dataclass
class RunPreset:
    name: str
    steps: int
    num_images: int
    batch_size: int
    seed: int


@dataclass
class RunResult:
    name: str
    steps: int
    num_images: int
    batch_size: int
    seed: int
    runtime_seconds: float
    fid: float
    inception_score_mean: float
    inception_score_std: float
    channel_mean_generated: list[float]
    channel_std_generated: list[float]
    color_hist_l1: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DDPM pretrained demo with metrics and report artifacts")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Root directory for generated artifacts")
    parser.add_argument("--model-id", type=str, default=MODEL_ID, help="Hugging Face model id")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data"), help="Dataset cache directory")
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=["fast", "quality"],
        default=["fast", "quality"],
        help="Inference profiles to run",
    )
    parser.add_argument("--num-images", type=int, default=64, help="Number of generated images per profile")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size used for both generation and metric updates")
    parser.add_argument("--fast-steps", type=int, default=50, help="Denoising steps for the fast profile")
    parser.add_argument("--quality-steps", type=int, default=150, help="Denoising steps for the quality profile")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    return parser.parse_args()


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def load_pipeline(model_id: str, device: torch.device) -> DDPMPipeline:
    pipe = DDPMPipeline.from_pretrained(model_id)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    return pipe


def make_presets(args: argparse.Namespace) -> dict[str, RunPreset]:
    return {
        "fast": RunPreset(
            name="fast",
            steps=args.fast_steps,
            num_images=args.num_images,
            batch_size=args.batch_size,
            seed=args.seed,
        ),
        "quality": RunPreset(
            name="quality",
            steps=args.quality_steps,
            num_images=args.num_images,
            batch_size=args.batch_size,
            seed=args.seed + 1,
        ),
    }


def save_image_tensor_batch(images: torch.Tensor, out_dir: Path, start_idx: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, image_tensor in enumerate(images):
        image = torchvision.transforms.functional.to_pil_image(image_tensor)
        image.save(out_dir / f"{start_idx + idx:05d}.png")


def build_grid(images: torch.Tensor, output_path: Path, nrow: int = 8, title: str | None = None) -> None:
    grid = make_grid(images, nrow=nrow)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, output_path)

    if title:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(np.transpose(grid.numpy(), (1, 2, 0)))
        ax.axis("off")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(output_path.with_name(output_path.stem + "_annotated.png"), dpi=200)
        plt.close(fig)


def load_real_images(num_images: int, dataset_dir: Path) -> torch.Tensor:
    dataset = torchvision.datasets.CIFAR10(
        root=str(dataset_dir),
        train=True,
        download=True,
        transform=ToTensor(),
    )
    images = []
    for idx in range(num_images):
        image, _ = dataset[idx]
        images.append(image)
    return torch.stack(images)


def compute_hist_l1(real_images: torch.Tensor, generated_images: torch.Tensor, bins: int = 32) -> float:
    score = 0.0
    for c in range(3):
        real_hist = torch.histc(real_images[:, c], bins=bins, min=0.0, max=1.0)
        gen_hist = torch.histc(generated_images[:, c], bins=bins, min=0.0, max=1.0)
        real_hist = real_hist / real_hist.sum()
        gen_hist = gen_hist / gen_hist.sum()
        score += torch.abs(real_hist - gen_hist).sum().item()
    return float(score / 3.0)


def compute_metrics(real_images: torch.Tensor, generated_images: torch.Tensor, device: torch.device, batch_size: int) -> dict[str, Any]:
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    inception = InceptionScore(normalize=True).to(device)

    for i in range(0, real_images.shape[0], batch_size):
        real_batch = real_images[i : i + batch_size].to(device)
        fid.update(real_batch, real=True)

    for i in range(0, generated_images.shape[0], batch_size):
        gen_batch = generated_images[i : i + batch_size].to(device)
        fid.update(gen_batch, real=False)
        inception.update(gen_batch)

    fid_value = float(fid.compute().cpu().item())
    inception_mean, inception_std = inception.compute()

    return {
        "fid": fid_value,
        "inception_score_mean": float(inception_mean.cpu().item()),
        "inception_score_std": float(inception_std.cpu().item()),
        "channel_mean_generated": generated_images.mean(dim=(0, 2, 3)).tolist(),
        "channel_std_generated": generated_images.std(dim=(0, 2, 3)).tolist(),
        "color_hist_l1": compute_hist_l1(real_images, generated_images),
    }


def generate_images(pipe: DDPMPipeline, preset: RunPreset, run_dir: Path) -> torch.Tensor:
    generated_batches = []
    image_dir = run_dir / "generated"

    total_batches = int(np.ceil(preset.num_images / preset.batch_size))
    generator = torch.Generator(device="cpu").manual_seed(preset.seed)
    cursor = 0

    for batch_idx in tqdm(range(total_batches), desc=f"Generating ({preset.name})"):
        current_batch = min(preset.batch_size, preset.num_images - cursor)
        output = pipe(
            batch_size=current_batch,
            num_inference_steps=preset.steps,
            generator=generator,
            output_type="np",
        )
        batch_images = normalize_pipeline_output(output.images)
        generated_batches.append(batch_images)
        save_image_tensor_batch(batch_images, image_dir, cursor)
        cursor += current_batch

    return torch.cat(generated_batches, dim=0)


def normalize_pipeline_output(images: Any) -> torch.Tensor:
    if isinstance(images, torch.Tensor):
        return images.detach().cpu().clamp(0.0, 1.0)

    if isinstance(images, np.ndarray):
        if images.ndim != 4:
            raise ValueError(f"Expected ndarray image batch with 4 dims, got {images.shape}")
        tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float()
        return tensor.clamp(0.0, 1.0)

    if isinstance(images, list):
        tensor_list = [ToTensor()(img) for img in images]
        return torch.stack(tensor_list, dim=0).clamp(0.0, 1.0)

    raise TypeError(f"Unsupported output image type: {type(images)}")


def plot_run_comparison(results: list[RunResult], output_path: Path) -> None:
    names = [r.name for r in results]
    fid_values = [r.fid for r in results]
    is_values = [r.inception_score_mean for r in results]
    runtime_values = [r.runtime_seconds for r in results]

    x = np.arange(len(results))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, fid_values, width=width, label="FID (lower better)")
    ax.bar(x, is_values, width=width, label="Inception Score (higher better)")
    ax.bar(x + width, runtime_values, width=width, label="Runtime seconds")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("DDPM Profile Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_color_stats(real_images: torch.Tensor, results: list[RunResult], output_path: Path) -> None:
    channels = ["R", "G", "B"]
    real_mean = real_images.mean(dim=(0, 2, 3)).numpy()
    real_std = real_images.std(dim=(0, 2, 3)).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    x = np.arange(len(channels))
    width = 0.22

    axes[0].bar(x - width, real_mean, width=width, label="real")
    for idx, result in enumerate(results):
        shift = (idx + 1) * width
        axes[0].bar(x - width + shift, result.channel_mean_generated, width=width, label=result.name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(channels)
    axes[0].set_title("Channel Mean Comparison")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(x - width, real_std, width=width, label="real")
    for idx, result in enumerate(results):
        shift = (idx + 1) * width
        axes[1].bar(x - width + shift, result.channel_std_generated, width=width, label=result.name)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(channels)
    axes[1].set_title("Channel Std Comparison")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def create_markdown_report(
    report_path: Path,
    args: argparse.Namespace,
    model_id: str,
    device: torch.device,
    real_images: torch.Tensor,
    run_results: list[RunResult],
) -> None:
    real_mean = real_images.mean(dim=(0, 2, 3)).tolist()
    real_std = real_images.std(dim=(0, 2, 3)).tolist()

    best_fid = min(run_results, key=lambda r: r.fid)
    best_is = max(run_results, key=lambda r: r.inception_score_mean)

    lines = [
        "# DDPM Demonstration Report",
        "",
        "## Use Case",
        "Synthetic CIFAR-10 style image generation with a pre-trained DDPM model for rapid prototyping and data analysis.",
        "",
        "## Setup",
        f"- Model: `{model_id}`",
        "- Dataset: `CIFAR-10 (train split)`",
        f"- Device used: `{device}`",
        f"- Images per profile: `{args.num_images}`",
        f"- Batch size: `{args.batch_size}`",
        "",
        "## Real Data Baseline",
        f"- Real channel mean (R,G,B): `{[round(v, 4) for v in real_mean]}`",
        f"- Real channel std (R,G,B): `{[round(v, 4) for v in real_std]}`",
        "",
        "## Profile Metrics",
        "| Profile | Steps | Runtime (s) | FID (lower) | IS mean (higher) | IS std | Color hist L1 (lower) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for result in run_results:
        lines.append(
            f"| {result.name} | {result.steps} | {result.runtime_seconds:.2f} | {result.fid:.3f} | "
            f"{result.inception_score_mean:.3f} | {result.inception_score_std:.3f} | {result.color_hist_l1:.4f} |"
        )

    lines += [
        "",
        "## Key Findings",
        f"- Best FID profile: `{best_fid.name}` ({best_fid.fid:.3f}).",
        f"- Best Inception Score profile: `{best_is.name}` ({best_is.inception_score_mean:.3f}).",
        "- Lower FID and color histogram L1 indicate better alignment with CIFAR-10 distribution.",
        "",
        "## Artifacts",
        "- `plots/profile_comparison.png`",
        "- `plots/color_stats_comparison.png`",
        "- `real/real_samples.png`",
        "- `runs/<profile>/samples.png`",
        "- `summary.json` and `runs/<profile>/metrics.json`",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = detect_device()
    metrics_device = torch.device("cpu") if device.type == "mps" else device

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = args.output_dir / run_stamp
    output_root.mkdir(parents=True, exist_ok=True)

    config_path = output_root / "run_config.json"
    config_path.write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "profiles": args.profiles,
                "num_images": args.num_images,
                "batch_size": args.batch_size,
                "fast_steps": args.fast_steps,
                "quality_steps": args.quality_steps,
                "seed": args.seed,
                "device": str(device),
                "metrics_device": str(metrics_device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[INFO] Downloading CIFAR-10 into {args.dataset_dir} and loading baseline samples...")
    real_images = load_real_images(args.num_images, args.dataset_dir)

    real_dir = output_root / "real"
    real_dir.mkdir(parents=True, exist_ok=True)
    build_grid(real_images[:64], real_dir / "real_samples.png", nrow=8, title="Real CIFAR-10 Samples")

    print(f"[INFO] Loading pre-trained DDPM model: {args.model_id}")
    pipe = load_pipeline(args.model_id, device)

    presets = make_presets(args)
    run_results: list[RunResult] = []

    for profile_name in args.profiles:
        preset = presets[profile_name]
        run_dir = output_root / "runs" / profile_name
        run_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Running profile={profile_name} with {preset.steps} denoising steps...")
        t0 = time.perf_counter()
        generated_images = generate_images(pipe, preset, run_dir)
        runtime = time.perf_counter() - t0

        build_grid(
            generated_images[:64],
            run_dir / "samples.png",
            nrow=8,
            title=f"Generated Samples ({profile_name})",
        )

        metrics = compute_metrics(
            real_images=real_images,
            generated_images=generated_images,
            device=metrics_device,
            batch_size=args.batch_size,
        )

        result = RunResult(
            name=preset.name,
            steps=preset.steps,
            num_images=preset.num_images,
            batch_size=preset.batch_size,
            seed=preset.seed,
            runtime_seconds=runtime,
            fid=metrics["fid"],
            inception_score_mean=metrics["inception_score_mean"],
            inception_score_std=metrics["inception_score_std"],
            channel_mean_generated=metrics["channel_mean_generated"],
            channel_std_generated=metrics["channel_std_generated"],
            color_hist_l1=metrics["color_hist_l1"],
        )
        run_results.append(result)

        (run_dir / "metrics.json").write_text(
            json.dumps(asdict(result), indent=2),
            encoding="utf-8",
        )

    plots_dir = output_root / "plots"
    plot_run_comparison(run_results, plots_dir / "profile_comparison.png")
    plot_color_stats(real_images, run_results, plots_dir / "color_stats_comparison.png")

    summary = {
        "model_id": args.model_id,
        "dataset": "CIFAR-10 train split",
        "device": str(device),
        "metrics_device": str(metrics_device),
        "timestamp": run_stamp,
        "results": [asdict(r) for r in run_results],
    }
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    create_markdown_report(
        report_path=output_root / "REPORT.md",
        args=args,
        model_id=args.model_id,
        device=device,
        real_images=real_images,
        run_results=run_results,
    )

    print("[INFO] Demo completed successfully.")
    print(f"[INFO] Artifacts directory: {output_root}")


if __name__ == "__main__":
    main()
