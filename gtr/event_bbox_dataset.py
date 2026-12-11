#!/usr/bin/env python3
"""Dataset utilities for URBenchmark event-evidence bbox training.

The expected data root may contain both layouts:

1. Single-event leaf:
   event_name/img/*.jpg
   event_name/bbox/*.txt

2. Multi-cause leaf:
   event_name/cause_name/img/*.jpg
   event_name/cause_name/bbox/*.txt

Each YOLO txt line is expected to be:
   class_id x_center y_center width height
where coordinates are normalized to [0, 1].
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class EventBboxSample:
    image_path: Path
    bbox_path: Path
    event_name: str
    cause_name: Optional[str]
    leaf_name: str


def discover_event_bbox_samples(root: str | Path, skip_empty_bbox: bool = False) -> List[EventBboxSample]:
    """Discover samples from every directory that has paired img/ and bbox/ subfolders."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    samples: List[EventBboxSample] = []
    for img_dir in sorted(p for p in root.rglob("img") if p.is_dir()):
        leaf_dir = img_dir.parent
        bbox_dir = leaf_dir / "bbox"
        if not bbox_dir.is_dir():
            continue

        rel_parts = leaf_dir.relative_to(root).parts
        if not rel_parts:
            continue
        event_name = rel_parts[0]
        cause_name = rel_parts[1] if len(rel_parts) > 1 else None
        leaf_name = "/".join(rel_parts)

        for image_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
            bbox_path = bbox_dir / f"{image_path.stem}.txt"
            if not bbox_path.exists():
                continue
            if skip_empty_bbox and not bbox_path.read_text().strip():
                continue
            samples.append(
                EventBboxSample(
                    image_path=image_path,
                    bbox_path=bbox_path,
                    event_name=event_name,
                    cause_name=cause_name,
                    leaf_name=leaf_name,
                )
            )
    return samples


def read_yolo_boxes(path: str | Path) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read YOLO normalized boxes.

    Returns:
        boxes: FloatTensor [M, 4] in normalized xyxy coordinates.
        classes: LongTensor [M].
    """
    boxes: List[List[float]] = []
    classes: List[int] = []
    path = Path(path)
    if not path.exists():
        return torch.empty(0, 4), torch.empty(0, dtype=torch.long)

    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls, xc, yc, w, h = parts[:5]
        try:
            cls_id = int(float(cls))
            xc_f, yc_f, w_f, h_f = float(xc), float(yc), float(w), float(h)
        except ValueError:
            continue
        x1 = max(0.0, xc_f - w_f / 2.0)
        y1 = max(0.0, yc_f - h_f / 2.0)
        x2 = min(1.0, xc_f + w_f / 2.0)
        y2 = min(1.0, yc_f + h_f / 2.0)
        if x2 <= x1 or y2 <= y1:
            continue
        classes.append(cls_id)
        boxes.append([x1, y1, x2, y2])

    if not boxes:
        return torch.empty(0, 4), torch.empty(0, dtype=torch.long)
    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(classes, dtype=torch.long)


def boxes_to_window_targets(
    boxes_xyxy: torch.Tensor,
    grid_hw: Tuple[int, int],
    window_size: int,
    min_positive: float = 0.05,
    center_sigma: float = 0.5,
    edge_weight: float = 0.5,
) -> torch.Tensor:
    """Convert normalized evidence boxes into soft window labels.

    The target combines two cues:

    1. overlap: area(window intersection bbox) / area(window)
    2. center prior: windows closer to the bbox center receive stronger labels

    This matches evidence-region annotations where the bbox is centered on key
    visual evidence but intentionally keeps a little surrounding context.
    """
    grid_h, grid_w = grid_hw
    num_window_h = (grid_h + window_size - 1) // window_size
    num_window_w = (grid_w + window_size - 1) // window_size
    targets = torch.zeros(num_window_h, num_window_w, dtype=torch.float32)
    if boxes_xyxy.numel() == 0:
        return targets.flatten()

    boxes = boxes_xyxy.clone()
    boxes[:, [0, 2]] *= grid_w
    boxes[:, [1, 3]] *= grid_h

    for wy in range(num_window_h):
        for wx in range(num_window_w):
            x1 = float(wx * window_size)
            y1 = float(wy * window_size)
            x2 = float(min((wx + 1) * window_size, grid_w))
            y2 = float(min((wy + 1) * window_size, grid_h))
            window_area = max((x2 - x1) * (y2 - y1), 1.0)

            inter_x1 = torch.clamp(boxes[:, 0], min=x1, max=x2)
            inter_y1 = torch.clamp(boxes[:, 1], min=y1, max=y2)
            inter_x2 = torch.clamp(boxes[:, 2], min=x1, max=x2)
            inter_y2 = torch.clamp(boxes[:, 3], min=y1, max=y2)
            inter = (inter_x2 - inter_x1).clamp_min(0) * (inter_y2 - inter_y1).clamp_min(0)
            overlap = inter / window_area
            box_w = (boxes[:, 2] - boxes[:, 0]).clamp_min(1e-6)
            box_h = (boxes[:, 3] - boxes[:, 1]).clamp_min(1e-6)
            box_cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
            box_cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
            win_cx = (x1 + x2) / 2.0
            win_cy = (y1 + y2) / 2.0
            norm_dist2 = ((win_cx - box_cx) / box_w) ** 2 + ((win_cy - box_cy) / box_h) ** 2
            center_prior = torch.exp(-norm_dist2 / max(2.0 * center_sigma * center_sigma, 1e-6))
            score = (overlap * (edge_weight + (1.0 - edge_weight) * center_prior)).max()
            if score >= min_positive:
                targets[wy, wx] = score
    return targets.flatten()


def letterbox_image_and_boxes(
    image: Image.Image,
    boxes_xyxy: torch.Tensor,
    image_size: int,
    fill: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[Image.Image, torch.Tensor]:
    """Resize with unchanged aspect ratio and pad to image_size x image_size."""
    orig_w, orig_h = image.size
    scale = min(image_size / orig_w, image_size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_x = (image_size - new_w) // 2
    pad_y = (image_size - new_h) // 2

    resized = image.resize((new_w, new_h), Image.BICUBIC)
    canvas = Image.new("RGB", (image_size, image_size), fill)
    canvas.paste(resized, (pad_x, pad_y))

    if boxes_xyxy.numel() == 0:
        return canvas, boxes_xyxy

    boxes = boxes_xyxy.clone()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] * orig_w * scale + pad_x) / image_size
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] * orig_h * scale + pad_y) / image_size
    boxes = boxes.clamp(0.0, 1.0)
    return canvas, boxes


class EventAnalysisBboxDataset(Dataset):
    """Image, bbox, and event-label dataset for stage-1 GTR training."""

    def __init__(
        self,
        root: str | Path,
        image_size: int = 448,
        patch_size: int = 16,
        window_size: int = 4,
        label_level: str = "event",
        resize_mode: str = "letterbox",
        samples: Optional[Sequence[EventBboxSample]] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
        skip_empty_bbox: bool = False,
    ) -> None:
        if label_level not in {"event", "leaf"}:
            raise ValueError("label_level must be 'event' or 'leaf'.")
        if resize_mode not in {"letterbox", "stretch"}:
            raise ValueError("resize_mode must be 'letterbox' or 'stretch'.")
        self.root = Path(root)
        self.image_size = image_size
        self.patch_size = patch_size
        self.window_size = window_size
        self.grid_hw = (image_size // patch_size, image_size // patch_size)
        self.label_level = label_level
        self.resize_mode = resize_mode
        self.samples = list(samples) if samples is not None else discover_event_bbox_samples(root, skip_empty_bbox)
        if not self.samples:
            raise RuntimeError(f"No samples found under {root}")

        label_names = [self._label_name(sample) for sample in self.samples]
        self.class_to_idx = class_to_idx or {name: idx for idx, name in enumerate(sorted(set(label_names)))}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def _label_name(self, sample: EventBboxSample) -> str:
        return sample.event_name if self.label_level == "event" else sample.leaf_name

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        boxes, yolo_classes = read_yolo_boxes(sample.bbox_path)
        if self.resize_mode == "letterbox":
            image, boxes = letterbox_image_and_boxes(image, boxes, self.image_size)
        else:
            image = image.resize((self.image_size, self.image_size), Image.BICUBIC)
        image_tensor = self.normalize(TF.to_tensor(image))
        route_targets = boxes_to_window_targets(boxes, self.grid_hw, self.window_size)
        label_name = self._label_name(sample)

        return {
            "image": image_tensor,
            "route_targets": route_targets,
            "event_label": torch.tensor(self.class_to_idx[label_name], dtype=torch.long),
            "boxes": boxes,
            "yolo_classes": yolo_classes,
            "image_path": str(sample.image_path),
            "bbox_path": str(sample.bbox_path),
            "event_name": sample.event_name,
            "cause_name": sample.cause_name or "",
            "leaf_name": sample.leaf_name,
        }


def collate_event_bbox_batch(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "route_targets": torch.stack([item["route_targets"] for item in batch]),
        "event_label": torch.stack([item["event_label"] for item in batch]),
        "boxes": [item["boxes"] for item in batch],
        "yolo_classes": [item["yolo_classes"] for item in batch],
        "image_path": [item["image_path"] for item in batch],
        "bbox_path": [item["bbox_path"] for item in batch],
        "event_name": [item["event_name"] for item in batch],
        "cause_name": [item["cause_name"] for item in batch],
        "leaf_name": [item["leaf_name"] for item in batch],
    }
