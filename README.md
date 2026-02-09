# DDPM Pretrained Demonstration (No Training)

This project demonstrates a **Denoising Diffusion Probabilistic Model (DDPM)** using a pretrained checkpoint and a standard dataset, fully reproducible with `uv`.

## Use Case
Fast synthetic image generation in **CIFAR-10 style** for report/demo workflows without training from scratch.

- Pretrained model: `google/ddpm-cifar10-32`
- Dataset: `CIFAR-10` (auto-downloaded)
- Outputs: generated images, comparison charts, JSON metrics, markdown report

## Environment (uv)
```bash
uv sync
```

## Run Demo
```bash
uv run python main.py \
  --output-dir artifacts \
  --profiles fast quality \
  --num-images 64 \
  --batch-size 16 \
  --fast-steps 50 \
  --quality-steps 150
```

## Generated Artifacts
Each run creates a timestamped folder:

- `artifacts/<timestamp>/summary.json`
- `artifacts/<timestamp>/REPORT.md`
- `artifacts/<timestamp>/plots/profile_comparison.png`
- `artifacts/<timestamp>/plots/color_stats_comparison.png`
- `artifacts/<timestamp>/real/real_samples.png`
- `artifacts/<timestamp>/runs/fast/samples.png`
- `artifacts/<timestamp>/runs/quality/samples.png`
- `artifacts/<timestamp>/runs/<profile>/generated/*.png`

## Latest Run Snapshot
From `artifacts/20260209_102316/summary.json`:

- `fast` (50 steps): FID `215.172`, IS `3.139 +/- 0.905`, runtime `28.50s`
- `quality` (150 steps): FID `212.607`, IS `3.171 +/- 0.861`, runtime `90.05s`

`quality` profile performs better on both FID and Inception Score for this quick demo setup.

## Notes on Metric Quality
For publication-grade FID/IS stability, increase sample count (e.g., 1k to 10k images) and run the `quality` profile with more denoising steps.
