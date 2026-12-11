"""Shared data loading, routing losses, metrics, and distributed training utilities."""
from __future__ import annotations
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
from event_bbox_dataset import EventBboxSample, discover_event_bbox_samples, read_yolo_boxes


class EventAnalysisPILDataset(Dataset):
    """Dataset returning PIL images and raw normalized bbox annotations."""

    def __init__(
        self,
        root: str | Path,
        label_level: str = "event",
        samples: List[EventBboxSample] | None = None,
        class_to_idx: Dict[str, int] | None = None,
        skip_empty_bbox: bool = False,
        augment: bool = False,
        hflip_prob: float = 0.5,
        color_jitter: float = 0.15,
    ) -> None:
        if label_level not in {"event", "leaf"}:
            raise ValueError("label_level must be 'event' or 'leaf'.")
        self.root = Path(root)
        self.label_level = label_level
        self.samples = samples or discover_event_bbox_samples(root, skip_empty_bbox=skip_empty_bbox)
        label_names = [self._label_name(sample) for sample in self.samples]
        self.class_to_idx = class_to_idx or {name: idx for idx, name in enumerate(sorted(set(label_names)))}
        self.augment = augment
        self.hflip_prob = hflip_prob
        self.color_jitter = color_jitter

    def _label_name(self, sample: EventBboxSample) -> str:
        return sample.event_name if self.label_level == "event" else sample.leaf_name

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_train_augment(self, image: Image.Image, boxes: torch.Tensor) -> Tuple[Image.Image, torch.Tensor]:
        if random.random() < self.hflip_prob:
            image = ImageOps.mirror(image)
            if boxes.numel() > 0:
                boxes = boxes.clone()
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = 1.0 - x2
                boxes[:, 2] = 1.0 - x1

        jitter = max(float(self.color_jitter), 0.0)
        if jitter > 0:
            for enhancer_cls in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                factor = random.uniform(1.0 - jitter, 1.0 + jitter)
                image = enhancer_cls(image).enhance(factor)
        return image, boxes

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = self.samples[index]
        boxes, yolo_classes = read_yolo_boxes(sample.bbox_path)
        image = Image.open(sample.image_path).convert("RGB")
        if self.augment:
            image, boxes = self._apply_train_augment(image, boxes)
        label_name = self._label_name(sample)
        return {
            "image": image,
            "boxes": boxes,
            "yolo_classes": yolo_classes,
            "event_label": torch.tensor(self.class_to_idx[label_name], dtype=torch.long),
            "image_path": str(sample.image_path),
            "bbox_path": str(sample.bbox_path),
            "event_name": sample.event_name,
            "cause_name": sample.cause_name or "",
            "leaf_name": sample.leaf_name,
        }


def collate_pil_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "images": [item["image"] for item in batch],
        "boxes": [item["boxes"] for item in batch],
        "yolo_classes": [item["yolo_classes"] for item in batch],
        "event_label": torch.stack([item["event_label"] for item in batch]),
        "image_path": [item["image_path"] for item in batch],
        "bbox_path": [item["bbox_path"] for item in batch],
        "event_name": [item["event_name"] for item in batch],
        "cause_name": [item["cause_name"] for item in batch],
        "leaf_name": [item["leaf_name"] for item in batch],
    }


def route_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    positive = (targets > 0).float().sum()
    negative = (targets <= 0).float().sum()
    pos_weight = (negative / positive.clamp_min(1.0)).clamp(1.0, 20.0)
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)


@torch.no_grad()
def route_recall_at_target_k(logits: torch.Tensor, targets: torch.Tensor) -> float:
    recalls = []
    for sample_logits, sample_targets in zip(logits, targets):
        positive = sample_targets > 0
        pos_count = int(positive.sum().item())
        if pos_count == 0:
            continue
        selected = sample_logits.topk(pos_count).indices
        hit = positive[selected].float().sum().item()
        recalls.append(hit / pos_count)
    return float(sum(recalls) / len(recalls)) if recalls else math.nan


@torch.no_grad()
def route_precision_at_topk(
    logits: torch.Tensor,
    targets: torch.Tensor,
    selected_windows: torch.Tensor | None = None,
    topk_ratio: float | None = None,
) -> float:
    precisions = []
    for sample_idx, (sample_logits, sample_targets) in enumerate(zip(logits, targets)):
        positive = sample_targets > 0
        if selected_windows is not None:
            selected = selected_windows[sample_idx]
        else:
            if topk_ratio is None:
                raise ValueError("topk_ratio is required when selected_windows is not provided.")
            k = max(1, int(sample_logits.numel() * topk_ratio))
            selected = sample_logits.topk(k).indices
        hit = positive[selected].float().sum().item()
        precisions.append(hit / max(int(selected.numel()), 1))
    return float(sum(precisions) / len(precisions)) if precisions else math.nan


def split_indices(num_items: int, val_ratio: float, seed: int) -> Tuple[list[int], list[int]]:
    indices = list(range(num_items))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_count = max(1, int(round(num_items * val_ratio))) if num_items > 1 else 0
    return indices[val_count:], indices[:val_count]


def make_loader(dataset: Dataset, indices: Iterable[int], batch_size: int, num_workers: int, shuffle: bool, distributed: bool) -> DataLoader:
    subset = Subset(dataset, list(indices))
    sampler = DistributedSampler(subset, shuffle=shuffle) if distributed else None
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_pil_batch,
        drop_last=False,
    )


def setup_distributed() -> Tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return distributed, rank, local_rank, world_size


def cleanup_distributed(distributed: bool) -> None:
    if distributed:
        dist.destroy_process_group()


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def print_epoch_progress(epoch: int, total_epochs: int, start_time: float, width: int = 30) -> None:
    elapsed = time.time() - start_time
    epoch_time = elapsed / max(epoch, 1)
    eta = epoch_time * max(total_epochs - epoch, 0)
    pct = 100.0 * epoch / max(total_epochs, 1)
    filled = int(width * epoch / max(total_epochs, 1))
    bar = "=" * filled + "." * (width - filled)
    print(f"training progress [{bar}] {epoch}/{total_epochs} ({pct:.1f}%) elapsed {format_seconds(elapsed)} eta {format_seconds(eta)}", flush=True)


def append_log_line(log_path: Path, line: str) -> None:
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def reduce_scalar(value: float, device: torch.device, distributed: bool) -> float:
    if not distributed:
        return value
    tensor = torch.tensor(value, device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item() / dist.get_world_size())
