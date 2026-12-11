#!/usr/bin/env python3
"""Train GTR as a router-only module on Qwen2.5-VL visual tokens.

This variant removes the event classification head completely. The trained GTR
only learns bbox-supervised visual evidence routing and is intended for
downstream use as a Qwen visual-token router / evidence selector, not as an
event-label predictor.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from event_bbox_dataset import boxes_to_window_targets, discover_event_bbox_samples
from gtr_router import GovernanceRelevanceTokenRouter, selected_windows_to_image_bboxes
from m_scale_enhan_gtr_router import (
    AdaptiveScaleGovernanceRelevanceTokenRouter,
    BudgetAdaptiveScaleGovernanceRelevanceTokenRouter,
)


def normalized_xyxy_to_image_bboxes(boxes: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty(0, 4, dtype=torch.float32)
    width, height = image_size
    pixel_boxes = boxes.detach().cpu().float().clone()
    pixel_boxes[:, [0, 2]] *= width
    pixel_boxes[:, [1, 3]] *= height
    return pixel_boxes


def union_mask_from_boxes(boxes: torch.Tensor, image_size: Tuple[int, int]) -> np.ndarray:
    width, height = image_size
    mask = np.zeros((height, width), dtype=bool)
    if boxes.numel() == 0:
        return mask
    for box in boxes.detach().cpu().tolist():
        x1, y1, x2, y2 = box
        x1 = max(0, min(width, int(round(x1))))
        y1 = max(0, min(height, int(round(y1))))
        x2 = max(0, min(width, int(round(x2))))
        y2 = max(0, min(height, int(round(y2))))
        if x2 <= x1 or y2 <= y1:
            continue
        mask[y1:y2, x1:x2] = True
    return mask


def miou_between_selected_and_gt(
    selected_pixel_boxes: torch.Tensor,
    gt_pixel_boxes: torch.Tensor,
    image_size: Tuple[int, int],
) -> float:
    selected_mask = union_mask_from_boxes(selected_pixel_boxes, image_size)
    gt_mask = union_mask_from_boxes(gt_pixel_boxes, image_size)
    union = np.logical_or(selected_mask, gt_mask).sum()
    if union == 0:
        return float("nan")
    intersection = np.logical_and(selected_mask, gt_mask).sum()
    return float(intersection / union)


@torch.no_grad()
def selected_recall_at_topk(targets: torch.Tensor, selected_windows: torch.Tensor) -> float:
    """Recall of bbox-positive windows under the router's selected top-k set."""
    recalls = []
    for sample_targets, sample_selected in zip(targets, selected_windows):
        positive = sample_targets > 0
        positive_count = int(positive.sum().item())
        if positive_count == 0:
            continue
        hits = positive[sample_selected].float().sum().item()
        recalls.append(hits / positive_count)
    return float(sum(recalls) / len(recalls)) if recalls else math.nan


from training_utils import (
    EventAnalysisPILDataset,
    append_log_line,
    cleanup_distributed,
    make_loader,
    print_epoch_progress,
    reduce_scalar,
    route_bce_loss,
    route_precision_at_topk,
    route_recall_at_target_k,
    setup_distributed,
    split_indices,
)


def select_deterministic_train_subset(
    train_indices: List[int],
    label_names: List[str],
    samples,
    ratio: float,
) -> List[int]:
    """Select a class-balanced, deterministic subset from the fixed train split."""
    if not 0 < ratio <= 1:
        raise ValueError("--train-data-ratio must satisfy 0 < ratio <= 1.")
    if ratio >= 1:
        return list(train_indices)

    grouped: Dict[str, List[int]] = {}
    train_set = set(train_indices)
    for idx, label in enumerate(label_names):
        if idx in train_set:
            grouped.setdefault(label, []).append(idx)

    selected: List[int] = []
    for label in sorted(grouped):
        group = sorted(grouped[label], key=lambda i: str(samples[i].image_path))
        keep = max(1, int(round(len(group) * ratio)))
        if keep >= len(group):
            selected.extend(group)
            continue
        if keep == 1:
            selected.append(group[len(group) // 2])
            continue
        step = (len(group) - 1) / (keep - 1)
        positions = sorted({int(round(i * step)) for i in range(keep)})
        while len(positions) < keep:
            for pos in range(len(group)):
                if pos not in positions:
                    positions.append(pos)
                    if len(positions) == keep:
                        break
        selected.extend(group[pos] for pos in sorted(positions[:keep]))
    return sorted(selected)


def append_train_data_ratio_to_output_dir(output_dir: str, train_data_ratio: float) -> str:
    ratio_text = f"{train_data_ratio:.4f}".rstrip("0").rstrip(".")
    path = Path(output_dir)
    suffix = f"_dataratio{ratio_text}"
    if path.name.endswith(suffix):
        return str(path)
    return str(path.with_name(path.name + suffix))


def freeze_router_only_unused_parameters(
    router: nn.Module,
    budget_loss_weight: float,
) -> List[str]:
    """Freeze GTR branches that do not participate in the bbox routing loss."""
    frozen_modules = []
    enhancer = getattr(router, "enhancer", None)
    if enhancer is not None:
        enhancer.requires_grad_(False)
        frozen_modules.append("enhancer")
    budget_head = getattr(router, "budget_head", None)
    if budget_head is not None and budget_loss_weight <= 0:
        budget_head.requires_grad_(False)
        frozen_modules.append("budget_head")
    return frozen_modules


class QwenVisionGTRRouterOnly(nn.Module):
    """Frozen Qwen visual encoder plus trainable GTR router."""

    def __init__(
        self,
        model_path: str,
        window_size: int = 4,
        window_sizes: Tuple[int, ...] = (2, 4, 8),
        topk_ratio: float = 0.15,
        bottleneck_size: int = 256,
        freeze_vision: bool = True,
        torch_dtype: str = "bfloat16",
        router_type: str = "adaptive_multiscale",
        budget_min_ratio: float = 0.03,
        budget_max_ratio: float = 0.30,
    ) -> None:
        super().__init__()
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[torch_dtype]
        qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
        self.visual = qwen.visual if hasattr(qwen, "visual") else qwen.model.visual
        del qwen
        self.visual_hidden_size = self.visual.config.out_hidden_size
        self.freeze_vision = freeze_vision
        if freeze_vision:
            self.visual.eval()
            for param in self.visual.parameters():
                param.requires_grad_(False)

        if router_type == "single":
            self.gtr = GovernanceRelevanceTokenRouter(
                hidden_size=self.visual_hidden_size,
                bottleneck_size=bottleneck_size,
                topk_ratio=topk_ratio,
                window_size=window_size,
            )
        elif router_type == "adaptive_multiscale":
            self.gtr = AdaptiveScaleGovernanceRelevanceTokenRouter(
                hidden_size=self.visual_hidden_size,
                bottleneck_size=bottleneck_size,
                topk_ratio=topk_ratio,
                window_sizes=window_sizes,
                base_window_size=window_size,
            )
        elif router_type == "budget_adaptive_multiscale":
            self.gtr = BudgetAdaptiveScaleGovernanceRelevanceTokenRouter(
                hidden_size=self.visual_hidden_size,
                bottleneck_size=bottleneck_size,
                topk_ratio=topk_ratio,
                window_sizes=window_sizes,
                base_window_size=window_size,
                budget_min_ratio=budget_min_ratio,
                budget_max_ratio=budget_max_ratio,
            )
        else:
            raise ValueError(f"Unsupported router_type: {router_type}")

    def encode_visual(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> List[Tuple[torch.Tensor, Tuple[int, int]]]:
        if self.freeze_vision:
            with torch.no_grad():
                visual_out = self.visual(pixel_values, grid_thw=image_grid_thw)
        else:
            visual_out = self.visual(pixel_values, grid_thw=image_grid_thw)

        merged_tokens = visual_out.pooler_output if hasattr(visual_out, "pooler_output") else visual_out
        tokens_and_grids: List[Tuple[torch.Tensor, Tuple[int, int]]] = []
        offset = 0
        merge = self.visual.config.spatial_merge_size
        for grid_t, grid_h, grid_w in image_grid_thw.tolist():
            merged_h = grid_h // merge
            merged_w = grid_w // merge
            length = grid_t * merged_h * merged_w
            if grid_t != 1:
                raise ValueError("This training script currently expects images with grid_t=1.")
            tokens = merged_tokens[offset: offset + length].float()
            if self.freeze_vision:
                tokens = tokens.detach()
            tokens_and_grids.append((tokens, (merged_h, merged_w)))
            offset += length
        return tokens_and_grids

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        boxes: List[torch.Tensor],
        image_sizes: List[Tuple[int, int]],
        aux_scale_loss_weight: float = 0.0,
        budget_loss_weight: float = 0.0,
    ) -> Dict[str, object]:
        tokens_and_grids = self.encode_visual(pixel_values, image_grid_thw)
        route_losses = []
        budget_losses = []
        budget_pred_ratios = []
        budget_target_ratios = []
        route_recalls = []
        selected_recalls = []
        route_precisions = []
        route_fixed18_mious = []

        for sample_idx, (tokens, grid_hw) in enumerate(tokens_and_grids):
            tokens_batched = tokens.unsqueeze(0)
            gtr_out = self.gtr(tokens_batched, grid_hw=grid_hw, return_details=False)
            gtr_module = self.gtr.module if isinstance(self.gtr, DDP) else self.gtr
            route_targets = boxes_to_window_targets(
                boxes[sample_idx].to(tokens.device),
                grid_hw=grid_hw,
                window_size=gtr_module.window_size,
            ).to(dtype=gtr_out.window_scores.dtype, device=tokens.device).unsqueeze(0)

            route_loss = route_bce_loss(gtr_out.window_scores, route_targets)
            if budget_loss_weight > 0 and hasattr(gtr_out, "predicted_budget_ratio"):
                target_budget_ratio = (route_targets > 0).to(gtr_out.predicted_budget_ratio.dtype).mean(dim=1)
                budget_loss = F.smooth_l1_loss(gtr_out.predicted_budget_ratio, target_budget_ratio)
                route_loss = route_loss + budget_loss_weight * budget_loss
                budget_losses.append(budget_loss)
                budget_pred_ratios.append(float(gtr_out.predicted_budget_ratio.detach().mean().item()))
                budget_target_ratios.append(float(target_budget_ratio.detach().mean().item()))
            if (
                aux_scale_loss_weight > 0
                and gtr_out.scale_window_scores is not None
                and gtr_out.scale_window_sizes is not None
            ):
                scale_losses = []
                for scale_scores, scale_window_size in zip(gtr_out.scale_window_scores, gtr_out.scale_window_sizes):
                    scale_targets = boxes_to_window_targets(
                        boxes[sample_idx].to(tokens.device),
                        grid_hw=grid_hw,
                        window_size=scale_window_size,
                    ).to(dtype=scale_scores.dtype, device=tokens.device).unsqueeze(0)
                    scale_losses.append(route_bce_loss(scale_scores, scale_targets))
                if scale_losses:
                    route_loss = route_loss + aux_scale_loss_weight * torch.stack(scale_losses).mean()

            route_losses.append(route_loss)
            route_recalls.append(route_recall_at_target_k(gtr_out.window_scores.detach(), route_targets.detach()))
            selected_recalls.append(
                selected_recall_at_topk(
                    route_targets.detach(),
                    gtr_out.selected_windows.detach(),
                )
            )
            route_precisions.append(
                route_precision_at_topk(
                    gtr_out.window_scores.detach(),
                    route_targets.detach(),
                    selected_windows=gtr_out.selected_windows.detach(),
                )
            )
            image_size = image_sizes[sample_idx]
            base_window_size = int(getattr(gtr_module, "base_window_size", getattr(gtr_module, "window_size", 4)))
            selected_pixel_boxes = selected_windows_to_image_bboxes(
                gtr_out.selected_windows.detach()[0].cpu(),
                grid_hw=grid_hw,
                image_size=image_size,
                window_size=base_window_size,
                window_grid_hw=gtr_out.window_grid_hw,
                padding_ratio=0.0,
            )
            gt_pixel_boxes = normalized_xyxy_to_image_bboxes(boxes[sample_idx], image_size)
            route_fixed18_mious.append(miou_between_selected_and_gt(selected_pixel_boxes, gt_pixel_boxes, image_size))

        return {
            "route_loss": torch.stack(route_losses).mean(),
            "budget_loss": torch.stack(budget_losses).mean() if budget_losses else torch.tensor(0.0, device=pixel_values.device),
            "budget_pred_ratio": sum(budget_pred_ratios) / max(len(budget_pred_ratios), 1),
            "budget_target_ratio": sum(budget_target_ratios) / max(len(budget_target_ratios), 1),
            "route_recall": route_recalls,
            "selected_recall": selected_recalls,
            "route_precision": route_precisions,
            "route_fixed18_miou": route_fixed18_mious,
        }


def run_epoch(
    model: nn.Module,
    processor: AutoProcessor,
    loader,
    device: torch.device,
    aux_scale_loss_weight: float,
    budget_loss_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    model.visual.eval()
    total_loss = total_count = 0.0
    total_budget_loss = 0.0
    budget_pred_ratios: List[float] = []
    budget_target_ratios: List[float] = []
    route_recalls: List[float] = []
    selected_recalls: List[float] = []
    route_precisions: List[float] = []
    route_fixed18_mious: List[float] = []

    for batch in loader:
        inputs = processor(
            images=batch["images"],
            text=["<|vision_start|><|image_pad|><|vision_end|>"] * len(batch["images"]),
            return_tensors="pt",
            padding=True,
        )
        pixel_values = inputs["pixel_values"].to(device)
        image_grid_thw = inputs["image_grid_thw"].to(device)

        with torch.set_grad_enabled(is_train):
            out = model(
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                boxes=batch["boxes"],
                image_sizes=[image.size for image in batch["images"]],
                aux_scale_loss_weight=aux_scale_loss_weight,
                budget_loss_weight=budget_loss_weight,
            )
            loss = out["route_loss"]
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = len(batch["images"])
        total_loss += loss.item() * batch_size
        total_budget_loss += float(out["budget_loss"].item()) * batch_size
        total_count += batch_size
        if out["budget_pred_ratio"] > 0 or out["budget_target_ratio"] > 0:
            budget_pred_ratios.append(float(out["budget_pred_ratio"]))
            budget_target_ratios.append(float(out["budget_target_ratio"]))
        route_recalls.extend([r for r in out["route_recall"] if not math.isnan(r)])
        selected_recalls.extend([r for r in out["selected_recall"] if not math.isnan(r)])
        route_precisions.extend([p for p in out["route_precision"] if not math.isnan(p)])
        route_fixed18_mious.extend([m for m in out["route_fixed18_miou"] if not math.isnan(m)])

    return {
        "loss": total_loss / max(total_count, 1),
        "route_loss": total_loss / max(total_count, 1),
        "budget_loss": total_budget_loss / max(total_count, 1),
        "budget_pred_ratio": sum(budget_pred_ratios) / max(len(budget_pred_ratios), 1),
        "budget_target_ratio": sum(budget_target_ratios) / max(len(budget_target_ratios), 1),
        "route_recall": sum(route_recalls) / max(len(route_recalls), 1),
        "selected_recall": sum(selected_recalls) / max(len(selected_recalls), 1),
        "route_precision": sum(route_precisions) / max(len(route_precisions), 1),
        "route_fixed18_miou": sum(route_fixed18_mious) / max(len(route_fixed18_mious), 1),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train router-only GTR on Qwen2.5-VL visual tokens.")
    parser.add_argument("--data-root", default="REPLACE_WITH_YOUR_DATASET_PATH")
    parser.add_argument("--model-path", default="REPLACE_WITH_YOUR_MODEL_PATH")
    parser.add_argument("--output-dir", default="checkpoints/GTR_Qwen_router_only")
    parser.add_argument("--label-level", choices=["event", "leaf"], default="leaf")
    parser.add_argument("--window-size", type=int, default=4)
    parser.add_argument(
        "--router-type",
        choices=["single", "adaptive_multiscale", "budget_adaptive_multiscale"],
        default="adaptive_multiscale",
    )
    parser.add_argument("--window-sizes", type=str, default="2,4,8", help="Comma-separated multi-scale window sizes.")
    parser.add_argument("--bottleneck-size", type=int, default=256)
    parser.add_argument("--topk-ratio", type=float, default=0.18)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--aux-scale-loss-weight", type=float, default=0.3)
    parser.add_argument("--budget-loss-weight", type=float, default=0.2)
    parser.add_argument("--budget-min-ratio", type=float, default=0.03)
    parser.add_argument("--budget-max-ratio", type=float, default=0.30)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--train-data-ratio",
        type=float,
        default=1.0,
        help="Deterministic class-balanced fraction of the fixed train split used for training, e.g. 0.1, 0.25, 0.5, 1.0.",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--skip-empty-bbox", action="store_true")
    parser.add_argument("--augment", dest="augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--hflip-prob", type=float, default=0.5)
    parser.add_argument("--color-jitter", type=float, default=0.15)
    parser.add_argument("--lr-scheduler", dest="lr_scheduler", action="store_true", default=True)
    parser.add_argument("--no-lr-scheduler", dest="lr_scheduler", action="store_false")
    parser.add_argument("--unfreeze-vision", action="store_true")
    parser.add_argument("--torch-dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir = append_train_data_ratio_to_output_dir(args.output_dir, args.train_data_ratio)
    distributed, rank, local_rank, world_size = setup_distributed()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    samples = discover_event_bbox_samples(args.data_root, skip_empty_bbox=args.skip_empty_bbox)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    label_names = [s.event_name if args.label_level == "event" else s.leaf_name for s in samples]
    class_to_idx = {name: idx for idx, name in enumerate(sorted(set(label_names)))}

    train_dataset = EventAnalysisPILDataset(
        args.data_root,
        label_level=args.label_level,
        samples=samples,
        class_to_idx=class_to_idx,
        skip_empty_bbox=args.skip_empty_bbox,
        augment=args.augment,
        hflip_prob=args.hflip_prob,
        color_jitter=args.color_jitter,
    )
    val_dataset = EventAnalysisPILDataset(
        args.data_root,
        label_level=args.label_level,
        samples=samples,
        class_to_idx=class_to_idx,
        skip_empty_bbox=args.skip_empty_bbox,
        augment=False,
    )
    train_idx, val_idx = split_indices(len(train_dataset), args.val_ratio, args.seed)
    full_train_count = len(train_idx)
    train_idx = select_deterministic_train_subset(train_idx, label_names, samples, args.train_data_ratio)
    train_loader = make_loader(train_dataset, train_idx, args.batch_size, args.num_workers, True, distributed)
    val_loader = make_loader(val_dataset, val_idx, args.batch_size, args.num_workers, False, distributed)

    processor = AutoProcessor.from_pretrained(args.model_path, use_fast=False)
    window_sizes = tuple(int(v.strip()) for v in args.window_sizes.split(",") if v.strip())
    model = QwenVisionGTRRouterOnly(
        model_path=args.model_path,
        window_size=args.window_size,
        window_sizes=window_sizes,
        topk_ratio=args.topk_ratio,
        bottleneck_size=args.bottleneck_size,
        freeze_vision=not args.unfreeze_vision,
        torch_dtype=args.torch_dtype,
        router_type=args.router_type,
        budget_min_ratio=args.budget_min_ratio,
        budget_max_ratio=args.budget_max_ratio,
    ).to(device)
    frozen_router_modules = freeze_router_only_unused_parameters(
        model.gtr,
        budget_loss_weight=args.budget_loss_weight,
    )

    if distributed:
        if rank == 0:
            print("Wrapping GTR router with DDP...", flush=True)
        model.gtr = DDP(
            model.gtr,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if rank == 0:
            print("GTR DDP wrapper ready.", flush=True)

    optimizer = torch.optim.AdamW([p for p in model.gtr.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
        if args.lr_scheduler
        else None
    )

    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "args": vars(args),
            "class_to_idx": class_to_idx,
            "world_size": world_size,
            "training_objective": "router_only_bbox_route_loss",
            "router_only_frozen_modules": frozen_router_modules,
            "full_train_count": full_train_count,
            "selected_train_count": len(train_idx),
            "val_count": len(val_idx),
        }
        metadata_text = json.dumps(metadata, indent=2, ensure_ascii=False)
        (output_dir / "metadata.json").write_text(metadata_text, encoding="utf-8")
        (output_dir / "train.log").write_text(f"metadata:\n{metadata_text}\n\nmetrics:\n", encoding="utf-8")
        print(
            f"Loaded {len(train_dataset)} samples, classes={len(class_to_idx)}, "
            f"train={len(train_idx)}/{full_train_count} ({args.train_data_ratio:.3f}), "
            f"val={len(val_idx)}, world_size={world_size}",
            flush=True,
        )

    best_score = -1.0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        if distributed and isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)
        train_metrics = run_epoch(
            model,
            processor,
            train_loader,
            device,
            args.aux_scale_loss_weight,
            args.budget_loss_weight,
            optimizer,
        )
        val_metrics = run_epoch(
            model,
            processor,
            val_loader,
            device,
            args.aux_scale_loss_weight,
            args.budget_loss_weight,
            optimizer=None,
        )
        if distributed:
            train_metrics = {k: reduce_scalar(v, device, distributed) for k, v in train_metrics.items()}
            val_metrics = {k: reduce_scalar(v, device, distributed) for k, v in val_metrics.items()}

        score = val_metrics["route_recall"] + val_metrics["route_precision"]
        current_lr = optimizer.param_groups[0]["lr"]
        if rank == 0:
            epoch_log_line = (
                f"epoch {epoch:03d} | "
                f"lr {current_lr:.6g} | "
                f"train loss {train_metrics['loss']:.4f} route {train_metrics['route_loss']:.4f} "
                f"recall {train_metrics['route_recall']:.3f} "
                f"selected_recall {train_metrics['selected_recall']:.3f} "
                f"precision {train_metrics['route_precision']:.3f} "
                f"fixed18_mIoU {train_metrics['route_fixed18_miou']:.3f} | "
                f"val loss {val_metrics['loss']:.4f} route {val_metrics['route_loss']:.4f} "
                f"recall {val_metrics['route_recall']:.3f} "
                f"selected_recall {val_metrics['selected_recall']:.3f} "
                f"precision {val_metrics['route_precision']:.3f} "
                f"fixed18_mIoU {val_metrics['route_fixed18_miou']:.3f}"
            )
            print(epoch_log_line, flush=True)
            append_log_line(output_dir / "train.log", epoch_log_line)
            print_epoch_progress(epoch, args.epochs, start)
            raw_gtr = model.gtr.module if isinstance(model.gtr, DDP) else model.gtr
            checkpoint = {
                "epoch": epoch,
                "gtr": raw_gtr.state_dict(),
                "class_to_idx": class_to_idx,
                "args": vars(args),
                "best_score_rule": "val_metrics['route_recall'] + val_metrics['route_precision']",
                "score": score,
                "lr": current_lr,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }
            torch.save(checkpoint, output_dir / "last.pt")
            if score > best_score:
                best_score = score
                torch.save(checkpoint, output_dir / "best.pt")
        if scheduler is not None:
            scheduler.step()

    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
