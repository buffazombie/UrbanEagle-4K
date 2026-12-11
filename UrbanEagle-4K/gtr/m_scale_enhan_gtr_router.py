#!/usr/bin/env python3
"""Enhanced multi-scale Governance-Relevance Token Router.

This router keeps the same external contract as GovernanceRelevanceTokenRouter
but scores evidence at multiple window sizes. Each scale has its own contextual
window encoder and router head. Scale score maps are broadcast back to the
original token grid and fused with token-adaptive scale weights.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gtr_router import (
    GTROutput,
    GatedResidualAdapter,
    GovernanceRelevanceTokenRouter,
    build_2d_sincos_position_embedding,
    token_bboxes_to_indices,
)


class WindowScaleRouter(nn.Module):
    """Contextual router for one window size."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck_size: int,
        window_size: int,
        context_depth: int,
        context_heads: int,
        context_dropout: float,
    ) -> None:
        super().__init__()
        self.window_size = window_size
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

        # Shared attention pooling inside each window. This replaces uniform
        # mean pooling and lets evidence-like tokens contribute more to the
        # window representation than background tokens.
        self.window_pool = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.Linear(bottleneck_size, 1),
        )
        self.router = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.Linear(bottleneck_size, 1),
        )

    def forward(self, visual_tokens: torch.Tensor, grid_hw: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        batch_size, num_tokens, hidden_size = visual_tokens.shape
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

        patches = token_grid.unfold(1, window, window).unfold(2, window, window)
        patches = patches.permute(0, 1, 2, 4, 5, 3).contiguous()
        patches = patches.reshape(batch_size, num_window_h * num_window_w, window * window, hidden_size)
        pool_logits = self.window_pool(patches).squeeze(-1)
        pool_weights = pool_logits.softmax(dim=2).to(dtype=patches.dtype)
        window_tokens = (patches * pool_weights.unsqueeze(-1)).sum(dim=2)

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
        score_grid = window_scores.reshape(batch_size, num_window_h, num_window_w)
        score_grid = score_grid.repeat_interleave(window, dim=1).repeat_interleave(window, dim=2)
        score_grid = score_grid[:, :height, :width]
        token_scores = score_grid.reshape(batch_size, num_tokens)
        return window_scores, token_scores, (num_window_h, num_window_w)


class AdaptiveScaleGovernanceRelevanceTokenRouter(nn.Module):
    """Multi-scale window router for goal-free governance evidence discovery.

    Args:
        hidden_size: Channel dimension of visual tokens.
        bottleneck_size: Hidden dimension of router/fusion MLPs.
        topk_ratio: Fraction of base-scale windows selected when topk is not given.
        window_sizes: Multi-scale window sizes, e.g. (2, 4, 8).
        base_window_size: Window size used for final top-k boxes and route loss.
        context_depth: Number of Transformer encoder layers per scale.
        context_heads: Attention heads per scale.
        context_dropout: Dropout inside Transformer context blocks.
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_size: int = 256,
        topk_ratio: float = 0.15,
        window_sizes: Sequence[int] = (2, 4, 8),
        base_window_size: Optional[int] = None,
        residual_scale: float = 1.0,
        context_depth: int = 2,
        context_heads: int = 8,
        context_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not window_sizes:
            raise ValueError("window_sizes must contain at least one scale.")
        if not 0 < topk_ratio <= 1:
            raise ValueError("topk_ratio must be in (0, 1].")
        window_sizes = tuple(int(w) for w in window_sizes)
        if any(w < 1 for w in window_sizes):
            raise ValueError("all window sizes must be >= 1.")

        self.hidden_size = hidden_size
        self.topk_ratio = topk_ratio
        self.window_sizes = window_sizes
        self.window_size = int(base_window_size or window_sizes[len(window_sizes) // 2])
        self.base_window_size = self.window_size

        self.scale_routers = nn.ModuleList(
            [
                WindowScaleRouter(
                    hidden_size=hidden_size,
                    bottleneck_size=bottleneck_size,
                    window_size=w,
                    context_depth=context_depth,
                    context_heads=context_heads,
                    context_dropout=context_dropout,
                )
                for w in window_sizes
            ]
        )
        # Token-adaptive scale fusion. A shared MLP predicts per-token weights
        # over scales, so each visual token can prefer fine, medium, or coarse
        # evidence according to its own content.
        self.scale_fusion = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.Linear(bottleneck_size, len(window_sizes)),
        )
        self.residual_scale = residual_scale
        self.enhancer = GatedResidualAdapter(hidden_size, bottleneck_size)

    def _pool_token_scores_to_base_windows(
        self,
        token_scores: torch.Tensor,
        grid_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        batch_size, num_tokens = token_scores.shape
        height, width = grid_hw
        window = self.base_window_size
        pad_h = (window - height % window) % window
        pad_w = (window - width % window) % window
        score_grid = token_scores.reshape(batch_size, height, width)
        if pad_h or pad_w:
            score_grid = F.pad(score_grid, (0, pad_w, 0, pad_h), value=score_grid.min().item())
        padded_h, padded_w = score_grid.shape[1], score_grid.shape[2]
        num_window_h, num_window_w = padded_h // window, padded_w // window
        patches = score_grid.unfold(1, window, window).unfold(2, window, window)
        base_scores = patches.contiguous().reshape(batch_size, num_window_h * num_window_w, window * window).mean(dim=-1)
        return base_scores, (num_window_h, num_window_w)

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

        scale_window_scores = []
        scale_window_grid_hws = []
        scale_token_scores = []
        for scale_router in self.scale_routers:
            window_scores, token_scores, window_grid_hw = scale_router(visual_tokens, grid_hw)
            scale_window_scores.append(window_scores)
            scale_window_grid_hws.append(window_grid_hw)
            scale_token_scores.append(token_scores)

        stacked_scores = torch.stack(scale_token_scores, dim=-1)  # [B, N, S]
        scale_weights = self.scale_fusion(visual_tokens).softmax(dim=-1).to(dtype=stacked_scores.dtype)
        token_scores = (stacked_scores * scale_weights).sum(dim=-1)

        window_scores, window_grid_hw = self._pool_token_scores_to_base_windows(token_scores, grid_hw)
        k = topk or max(1, int(window_scores.shape[1] * self.topk_ratio))
        k = min(k, window_scores.shape[1])
        selected_windows = window_scores.topk(k, dim=-1).indices

        selected_token_bboxes = None
        selected_indices = None
        selected_tokens = None
        score_map = None
        if return_details:
            selected_token_bboxes = GovernanceRelevanceTokenRouter.window_indices_to_token_bboxes(
                selected_windows,
                grid_hw=(height, width),
                window_size=self.base_window_size,
                window_grid_hw=window_grid_hw,
            )
            selected_indices = token_bboxes_to_indices(selected_token_bboxes, grid_hw=(height, width))
            gather_idx = selected_indices.unsqueeze(-1).expand(-1, -1, hidden_size)
            selected_tokens = torch.gather(visual_tokens, dim=1, index=gather_idx)
            score_map = token_scores.reshape(batch_size, height, width)

        gates = torch.sigmoid(token_scores).unsqueeze(-1)
        enhanced_tokens = self.enhancer(visual_tokens)
        weighted_tokens = visual_tokens + self.residual_scale * gates * enhanced_tokens

        return GTROutput(
            scores=token_scores,
            weighted_tokens=weighted_tokens,
            selected_indices=selected_indices,
            selected_tokens=selected_tokens,
            score_map=score_map,
            selected_windows=selected_windows,
            selected_token_bboxes=selected_token_bboxes,
            window_scores=window_scores,
            window_grid_hw=window_grid_hw,
            scale_window_scores=scale_window_scores,
            scale_window_grid_hws=scale_window_grid_hws,
            scale_window_sizes=list(self.window_sizes),
        )


class BudgetAdaptiveScaleGovernanceRelevanceTokenRouter(AdaptiveScaleGovernanceRelevanceTokenRouter):
    """Adaptive multi-scale router with a learnable evidence budget.

    This class keeps the original adaptive multi-scale scoring path unchanged,
    but replaces the fixed top-k ratio at inference time with a predicted
    per-image budget ratio:

        budget_ratio = min_ratio + sigmoid(MLP(global_tokens)) * (max_ratio - min_ratio)

    During training, callers can supervise ``predicted_budget_ratio`` with the
    positive-window ratio derived from bbox targets. For compatibility with the
    existing GTROutput dataclass, budget fields are attached as dynamic
    attributes on the returned output object.
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_size: int = 256,
        topk_ratio: float = 0.15,
        window_sizes: Sequence[int] = (2, 4, 8),
        base_window_size: Optional[int] = None,
        residual_scale: float = 1.0,
        context_depth: int = 2,
        context_heads: int = 8,
        context_dropout: float = 0.0,
        budget_min_ratio: float = 0.03,
        budget_max_ratio: float = 0.30,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            bottleneck_size=bottleneck_size,
            topk_ratio=topk_ratio,
            window_sizes=window_sizes,
            base_window_size=base_window_size,
            residual_scale=residual_scale,
            context_depth=context_depth,
            context_heads=context_heads,
            context_dropout=context_dropout,
        )
        if not 0 < budget_min_ratio <= budget_max_ratio <= 1:
            raise ValueError("budget_min_ratio and budget_max_ratio must satisfy 0 < min <= max <= 1.")
        self.budget_min_ratio = float(budget_min_ratio)
        self.budget_max_ratio = float(budget_max_ratio)
        self.budget_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.Linear(bottleneck_size, 1),
        )

    def predict_budget_ratio(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        global_context = visual_tokens.mean(dim=1)
        raw_ratio = torch.sigmoid(self.budget_head(global_context)).squeeze(-1)
        return self.budget_min_ratio + raw_ratio * (self.budget_max_ratio - self.budget_min_ratio)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        grid_hw: Tuple[int, int],
        topk: Optional[int] = None,
        return_details: bool = True,
    ) -> GTROutput:
        predicted_budget_ratio = self.predict_budget_ratio(visual_tokens)

        if topk is None:
            batch_size = visual_tokens.shape[0]
            height, width = grid_hw
            num_window_h = (height + self.base_window_size - 1) // self.base_window_size
            num_window_w = (width + self.base_window_size - 1) // self.base_window_size
            num_windows = num_window_h * num_window_w
            adaptive_k = (predicted_budget_ratio * num_windows).round().long().clamp(1, num_windows)
            # Current training / inference code feeds one image at a time. If a
            # future batched caller appears, use the largest budget to preserve
            # a rectangular selected_windows tensor and expose per-sample k.
            topk = int(adaptive_k.max().item())
        else:
            num_windows = None
            adaptive_k = torch.full(
                (visual_tokens.shape[0],),
                int(topk),
                dtype=torch.long,
                device=visual_tokens.device,
            )

        output = super().forward(visual_tokens, grid_hw=grid_hw, topk=topk, return_details=return_details)
        output.predicted_budget_ratio = predicted_budget_ratio
        output.adaptive_budget_k = adaptive_k
        output.budget_min_ratio = self.budget_min_ratio
        output.budget_max_ratio = self.budget_max_ratio
        return output
