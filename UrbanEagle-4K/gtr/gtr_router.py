#!/usr/bin/env python3
"""Lightweight Governance-Relevance Token Router (GTR).

GTR is a window-first router for low-altitude urban-governance imagery. It can
support two usage modes:

1. Shallow pipeline: score token windows -> map top-k windows to image bboxes ->
   crop candidate governance-evidence regions -> feed crops with original image.
2. Deep plug-in: score token windows -> broadcast scores to tokens -> residual
   fusion: original token + GTR-gated enhanced token -> decoder.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


ImageLike = Union[str, Path, Image.Image]


class GatedResidualAdapter(nn.Module):
    """GEGLU-style residual adapter for token enhancement.

    This is stronger than a plain two-layer MLP because the value branch is
    modulated by a learned gate branch, following the gated-MLP family used in
    modern Transformer FFNs.
    """

    def __init__(self, hidden_size: int, bottleneck_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.up = nn.Linear(hidden_size, bottleneck_size * 2)
        self.down = nn.Linear(bottleneck_size, hidden_size)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.up(self.norm(x)).chunk(2, dim=-1)
        return self.down(value * F.gelu(gate))


def build_2d_sincos_position_embedding(
    height: int,
    width: int,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create deterministic 2D sinusoidal position embeddings [1, H*W, C]."""
    half = hidden_size // 2
    quarter = max(1, half // 2)
    y = torch.arange(height, device=device, dtype=torch.float32)
    x = torch.arange(width, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")

    omega = torch.arange(quarter, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / max(quarter, 1)))
    y_embed = yy.reshape(-1, 1) * omega.reshape(1, -1)
    x_embed = xx.reshape(-1, 1) * omega.reshape(1, -1)
    pos = torch.cat([y_embed.sin(), y_embed.cos(), x_embed.sin(), x_embed.cos()], dim=-1)

    if pos.shape[-1] < hidden_size:
        pos = F.pad(pos, (0, hidden_size - pos.shape[-1]))
    elif pos.shape[-1] > hidden_size:
        pos = pos[:, :hidden_size]
    return pos.to(dtype=dtype).unsqueeze(0)


@dataclass
class GTROutput:
    # Token-level scores after window scores are broadcast back to tokens: [B, N]
    scores: torch.Tensor
    # Residual-fused visual tokens: V' = V + alpha * gate * Adapter(V)
    weighted_tokens: torch.Tensor
    # Token indices covered by selected top-k windows: [B, K * window_size^2] after clipping
    selected_indices: Optional[torch.Tensor]
    # Original visual tokens at selected_indices: [B, selected_token_count, C]
    selected_tokens: Optional[torch.Tensor]
    # Token score map in visual grid layout: [B, H, W]
    score_map: Optional[torch.Tensor]
    # Selected window ids in flattened window-grid layout: [B, K]
    selected_windows: torch.Tensor
    # Selected window bboxes in token-grid coordinates [x1, y1, x2, y2], half-open: [B, K, 4]
    selected_token_bboxes: Optional[torch.Tensor]
    # Raw window scores before broadcasting: [B, num_window_h * num_window_w]
    window_scores: torch.Tensor
    # Window grid layout after padding: (num_window_h, num_window_w)
    window_grid_hw: Tuple[int, int]
    # Optional per-scale raw window scores for auxiliary multi-scale training.
    scale_window_scores: Optional[List[torch.Tensor]] = None
    scale_window_grid_hws: Optional[List[Tuple[int, int]]] = None
    scale_window_sizes: Optional[List[int]] = None


class GovernanceRelevanceTokenRouter(nn.Module):
    """Window-level router for goal-free governance-relevant evidence discovery.

    Args:
        hidden_size: Channel dimension of visual tokens.
        bottleneck_size: Hidden dimension of router/fusion MLPs.
        topk_ratio: Fraction of windows selected when topk is not given.
        window_size: Size of non-overlapping token windows. Default 4.
        residual_scale: Strength of residual fusion.
        context_depth: Number of Transformer encoder layers over window tokens.
        context_heads: Attention heads used by the window-level Transformer.
        context_dropout: Dropout inside Transformer context blocks.

    Inputs:
        visual_tokens: [B, N, C].
        grid_hw: (H, W), the 2D layout of visual tokens.
        topk: Optional number of windows to select.

    Outputs:
        GTROutput with window scores, selected windows, token bboxes, and fused tokens.
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_size: int = 256,
        topk_ratio: float = 0.15,
        window_size: int = 4,
        residual_scale: float = 1.0,
        context_depth: int = 2,
        context_heads: int = 8,
        context_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0 < topk_ratio <= 1:
            raise ValueError("topk_ratio must be in (0, 1].")
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if context_depth < 0:
            raise ValueError("context_depth must be >= 0.")
        if context_heads < 1:
            raise ValueError("context_heads must be >= 1.")

        self.hidden_size = hidden_size
        self.topk_ratio = topk_ratio
        self.window_size = window_size
        self.residual_scale = residual_scale
        self.context_depth = context_depth

        if context_depth > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=context_heads,
                dim_feedforward=max(hidden_size * 2, bottleneck_size * 4),
                dropout=context_dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.window_context = nn.TransformerEncoder(encoder_layer, num_layers=context_depth)
            self.context_norm = nn.LayerNorm(hidden_size)
        else:
            self.window_context = nn.Identity()
            self.context_norm = nn.Identity()

        # Score each contextualized window token. The Transformer lets a window
        # decide relevance with awareness of neighboring and global scene cues.
        self.router = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.Linear(bottleneck_size, 1),
        )
        self.enhancer = GatedResidualAdapter(hidden_size, bottleneck_size)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        grid_hw: Tuple[int, int],
        topk: Optional[int] = None,
        return_details: bool = True,
    ) -> GTROutput:
        if visual_tokens.ndim != 3:
            raise ValueError("visual_tokens must have shape [B, N, C].")
        batch_size, num_tokens, hidden_size = visual_tokens.shape
        if hidden_size != self.hidden_size:
            raise ValueError(f"Expected hidden_size={self.hidden_size}, got {hidden_size}.")

        height, width = grid_hw
        if height * width != num_tokens:
            raise ValueError(f"grid_hw={grid_hw} does not match N={num_tokens}.")

        window = self.window_size
        pad_h = (window - height % window) % window
        pad_w = (window - width % window) % window
        token_grid = visual_tokens.reshape(batch_size, height, width, hidden_size)
        if pad_h or pad_w:
            token_grid = F.pad(token_grid, (0, 0, 0, pad_w, 0, pad_h))
        padded_h, padded_w = token_grid.shape[1], token_grid.shape[2]
        num_window_h, num_window_w = padded_h // window, padded_w // window

        # [B, Hn, Wn, wh, ww, C] -> [B, num_windows, wh*ww, C]
        patches = token_grid.unfold(1, window, window).unfold(2, window, window)
        patches = patches.permute(0, 1, 2, 4, 5, 3).contiguous()
        patches = patches.reshape(batch_size, num_window_h * num_window_w, window * window, hidden_size)
        window_tokens = patches.mean(dim=2)
        if self.context_depth > 0:
            pos = build_2d_sincos_position_embedding(
                num_window_h,
                num_window_w,
                hidden_size,
                device=window_tokens.device,
                dtype=window_tokens.dtype,
            )
            window_tokens = self.context_norm(self.window_context(window_tokens + pos))

        window_scores = self.router(window_tokens).squeeze(-1)
        k = topk or max(1, int(window_scores.shape[1] * self.topk_ratio))
        k = min(k, window_scores.shape[1])
        selected_windows = window_scores.topk(k, dim=-1).indices

        # Broadcast window scores back to original token grid.
        score_grid = window_scores.reshape(batch_size, num_window_h, num_window_w)
        score_grid = score_grid.repeat_interleave(window, dim=1).repeat_interleave(window, dim=2)
        score_grid = score_grid[:, :height, :width]
        token_scores = score_grid.reshape(batch_size, num_tokens)

        # Formal residual fusion: original token + GTR-gated enhanced token.
        gates = torch.sigmoid(token_scores).unsqueeze(-1)
        enhanced_tokens = self.enhancer(visual_tokens)
        weighted_tokens = visual_tokens + self.residual_scale * gates * enhanced_tokens

        selected_token_bboxes = None
        selected_indices = None
        selected_tokens = None
        score_map = None
        if return_details:
            selected_token_bboxes = self.window_indices_to_token_bboxes(
                selected_windows,
                grid_hw=(height, width),
                window_size=window,
                window_grid_hw=(num_window_h, num_window_w),
            )
            selected_indices = token_bboxes_to_indices(
                selected_token_bboxes,
                grid_hw=(height, width),
            )
            gather_idx = selected_indices.unsqueeze(-1).expand(-1, -1, hidden_size)
            selected_tokens = torch.gather(visual_tokens, dim=1, index=gather_idx)
            score_map = token_scores.reshape(batch_size, height, width)

        return GTROutput(
            scores=token_scores,
            weighted_tokens=weighted_tokens,
            selected_indices=selected_indices,
            selected_tokens=selected_tokens,
            score_map=score_map,
            selected_windows=selected_windows,
            selected_token_bboxes=selected_token_bboxes,
            window_scores=window_scores,
            window_grid_hw=(num_window_h, num_window_w),
        )

    @staticmethod
    def window_indices_to_token_bboxes(
        selected_windows: torch.Tensor,
        grid_hw: Tuple[int, int],
        window_size: int,
        window_grid_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Convert flattened window ids to token-grid bboxes [x1, y1, x2, y2].

        Coordinates are half-open and clipped to the original token grid.
        """
        height, width = grid_hw
        _, num_window_w = window_grid_hw
        rows = selected_windows // num_window_w
        cols = selected_windows % num_window_w
        x1 = cols * window_size
        y1 = rows * window_size
        x2 = torch.clamp(x1 + window_size, max=width)
        y2 = torch.clamp(y1 + window_size, max=height)
        return torch.stack([x1, y1, x2, y2], dim=-1).long()


def token_bboxes_to_image_bboxes(
    token_bboxes: torch.Tensor,
    grid_hw: Tuple[int, int],
    image_size: Tuple[int, int],
    padding_ratio: float = 0.0,
) -> torch.Tensor:
    """Map token-grid bboxes to image bboxes.

    Args:
        token_bboxes: [B, K, 4] or [K, 4], in [x1, y1, x2, y2] token coords.
        grid_hw: visual token grid (H, W).
        image_size: PIL-style image size (width, height).
        padding_ratio: optional expansion ratio around each bbox.

    Returns:
        Image bboxes in [x1, y1, x2, y2], half-open pixel coordinates.
    """
    squeeze = False
    if token_bboxes.ndim == 2:
        token_bboxes = token_bboxes.unsqueeze(0)
        squeeze = True
    token_bboxes = token_bboxes.float()
    grid_h, grid_w = grid_hw
    image_w, image_h = image_size

    scale = token_bboxes.new_tensor([image_w / grid_w, image_h / grid_h, image_w / grid_w, image_h / grid_h])
    boxes = token_bboxes * scale

    if padding_ratio > 0:
        wh = boxes[..., 2:4] - boxes[..., 0:2]
        pad = wh * padding_ratio
        boxes[..., 0:2] -= pad
        boxes[..., 2:4] += pad

    boxes[..., 0::2] = boxes[..., 0::2].clamp(0, image_w)
    boxes[..., 1::2] = boxes[..., 1::2].clamp(0, image_h)
    boxes = boxes.round().long()
    return boxes.squeeze(0) if squeeze else boxes


def token_bboxes_to_indices(token_bboxes: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
    """Convert token-grid bboxes to flattened token indices.

    Args:
        token_bboxes: [B, K, 4], [x1, y1, x2, y2].
        grid_hw: (H, W).

    Returns:
        Padded tensor [B, max_selected_tokens].
    """
    height, width = grid_hw
    batch_indices: List[torch.Tensor] = []
    for batch_idx in range(token_bboxes.shape[0]):
        indices = []
        for box in token_bboxes[batch_idx]:
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            for y in range(y1, y2):
                for x in range(x1, x2):
                    if 0 <= y < height and 0 <= x < width:
                        indices.append(y * width + x)
        if not indices:
            indices = [0]
        batch_indices.append(torch.tensor(indices, device=token_bboxes.device, dtype=torch.long))

    max_len = max(idx.numel() for idx in batch_indices)
    output = torch.zeros((len(batch_indices), max_len), device=token_bboxes.device, dtype=torch.long)
    for batch_idx, idx in enumerate(batch_indices):
        output[batch_idx, : idx.numel()] = idx
    return output


def crop_image_bboxes(
    image: ImageLike,
    image_bboxes: Union[torch.Tensor, Sequence[Sequence[int]]],
    save_dir: Optional[Union[str, Path]] = None,
    prefix: str = "gtr_crop",
) -> List[Image.Image]:
    """Crop image regions from image bboxes.

    Args:
        image: path or PIL image.
        image_bboxes: [K, 4] boxes in image pixel coordinates.
        save_dir: optional directory to save crop images.
        prefix: crop filename prefix when save_dir is given.

    Returns:
        List of PIL crop images.
    """
    if isinstance(image, (str, Path)):
        image_obj = Image.open(image).convert("RGB")
    else:
        image_obj = image.convert("RGB")

    if isinstance(image_bboxes, torch.Tensor):
        boxes = image_bboxes.detach().cpu().tolist()
    else:
        boxes = [list(b) for b in image_bboxes]

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    crops = []
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image_obj.crop((x1, y1, x2, y2))
        crops.append(crop)
        if save_dir is not None:
            crop.save(save_dir / f"{prefix}_{idx:02d}.jpg", quality=95)
    return crops


def selected_windows_to_image_bboxes(
    selected_windows: torch.Tensor,
    grid_hw: Tuple[int, int],
    image_size: Tuple[int, int],
    window_size: int,
    window_grid_hw: Optional[Tuple[int, int]] = None,
    padding_ratio: float = 0.0,
) -> torch.Tensor:
    """Convenience function: selected window ids -> image pixel bboxes."""
    height, width = grid_hw
    if window_grid_hw is None:
        window_grid_hw = ((height + window_size - 1) // window_size, (width + window_size - 1) // window_size)
    token_bboxes = GovernanceRelevanceTokenRouter.window_indices_to_token_bboxes(
        selected_windows,
        grid_hw=grid_hw,
        window_size=window_size,
        window_grid_hw=window_grid_hw,
    )
    return token_bboxes_to_image_bboxes(token_bboxes, grid_hw, image_size, padding_ratio=padding_ratio)
