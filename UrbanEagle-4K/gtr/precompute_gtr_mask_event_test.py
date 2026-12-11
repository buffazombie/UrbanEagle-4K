#!/usr/bin/env python3
"""Precompute GTR mask evidence images for every test image.

The script scans the event test root for all paired img/ and bbox/ leaves:

1. Single-cause layout:
   event_name/img/*.jpg
   event_name/bbox/*.txt

2. Multi-cause layout:
   event_name/cause_name/img/*.jpg
   event_name/cause_name/bbox/*.txt

For each leaf, a sibling mask/ folder is created and each image gets a
same-name mask image that preserves only GTR-selected evidence regions on a
black background. The default selection budget is a fixed top-k ratio of 0.18.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

from event_bbox_dataset import EventBboxSample, discover_event_bbox_samples
from checkpoint_utils import load_qwen_gtr


DEFAULT_TEST_ROOT = "REPLACE_WITH_YOUR_DATASET_PATH"


def make_black_mask_image(
    image: Image.Image,
    boxes: torch.Tensor,
) -> Image.Image:
    source = image.convert("RGB")
    masked = Image.new("RGB", source.size, (0, 0, 0))
    width, height = source.size
    for box in boxes.detach().cpu().tolist():
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        masked.paste(source.crop((x1, y1, x2, y2)), (x1, y1))
    return masked


def infer_selected_pixel_boxes(
    image_path: Path,
    model,
    processor: AutoProcessor,
    device: torch.device,
    topk_ratio: float,
) -> tuple[Image.Image, torch.Tensor]:
    image = Image.open(image_path).convert("RGB")
    inputs = processor(
        images=[image],
        text=["<|vision_start|><|image_pad|><|vision_end|>"],
        return_tensors="pt",
        padding=True,
    )
    pixel_values = inputs["pixel_values"].to(device)
    image_grid_thw = inputs["image_grid_thw"].to(device)

    with torch.no_grad():
        tokens, grid_hw = model.encode_visual(pixel_values, image_grid_thw)[0]

        gtr_module = model.gtr.module if hasattr(model.gtr, "module") else model.gtr
        base_window = int(getattr(gtr_module, "base_window_size", getattr(gtr_module, "window_size", 4)))
        num_window_h = (grid_hw[0] + base_window - 1) // base_window
        num_window_w = (grid_hw[1] + base_window - 1) // base_window
        num_windows = max(1, num_window_h * num_window_w)
        topk = max(1, int(round(num_windows * topk_ratio)))

        gtr_out = model.gtr(tokens.unsqueeze(0), grid_hw=grid_hw, topk=topk)

    from gtr_router import token_bboxes_to_image_bboxes

    selected_pixel_boxes = token_bboxes_to_image_bboxes(
        gtr_out.selected_token_bboxes[0].detach().cpu(),
        grid_hw=grid_hw,
        image_size=image.size,
        padding_ratio=0.0,
    )
    return image, selected_pixel_boxes


def output_mask_path(sample: EventBboxSample, mask_dirname: str) -> Path:
    leaf_dir = sample.image_path.parent.parent
    mask_dir = leaf_dir / mask_dirname
    return mask_dir / sample.image_path.name


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute GTR mask evidence images for the event test set.")
    parser.add_argument("--checkpoint", required=True, help="Path to GTR checkpoint, usually best.pt")
    parser.add_argument("--data-root", default=DEFAULT_TEST_ROOT, help="Event test root that contains img/ and bbox/ leaves")
    parser.add_argument(
        "--topk-ratio",
        type=float,
        default=0.18,
        help="Fixed top-k window ratio used to create evidence masks. Default: 0.18",
    )
    parser.add_argument(
        "--router-type",
        choices=["single", "adaptive_multiscale", "budget_adaptive_multiscale"],
        default=None,
        help="Optional override of router_type saved in checkpoint.",
    )
    parser.add_argument(
        "--mask-dirname",
        default="mask",
        help="Sibling output folder name under each event leaf, e.g. mask0.1, mask0.2, or mask.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing mask files. Default behavior skips already existing masks.",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    samples = discover_event_bbox_samples(data_root)
    if not samples:
        raise RuntimeError(f"No img/bbox samples found under: {data_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_qwen_gtr(args.checkpoint, device, router_type_override=args.router_type)
    processor = AutoProcessor.from_pretrained(checkpoint["args"]["model_path"], use_fast=False)

    print(f"[INFO] checkpoint: {args.checkpoint}")
    print(f"[INFO] data_root: {data_root}")
    print(f"[INFO] num_images: {len(samples)}")
    print(f"[INFO] topk_ratio: {args.topk_ratio}")
    print(f"[INFO] mask_dirname: {args.mask_dirname}")
    print(f"[INFO] router_type: {checkpoint['args'].get('router_type')}")

    saved = 0
    skipped = 0
    progress = tqdm(samples, total=len(samples), desc="Generating GTR masks", unit="img")
    for sample in progress:
        out_path = output_mask_path(sample, args.mask_dirname)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue

        image, selected_pixel_boxes = infer_selected_pixel_boxes(
            sample.image_path,
            model,
            processor,
            device,
            topk_ratio=args.topk_ratio,
        )
        mask_image = make_black_mask_image(image, selected_pixel_boxes)
        mask_image.save(out_path, quality=95)
        saved += 1
        progress.set_postfix(saved=saved, skipped=skipped)
    progress.close()

    print(f"[DONE] saved={saved} skipped={skipped} total={len(samples)}")


if __name__ == "__main__":
    main()
