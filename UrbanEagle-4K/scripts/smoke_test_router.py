"""CPU-only network/target smoke test; not a training-reproduction claim."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gtr'))
import torch
from event_bbox_dataset import boxes_to_window_targets
from m_scale_enhan_gtr_router import AdaptiveScaleGovernanceRelevanceTokenRouter

torch.manual_seed(42)
model = AdaptiveScaleGovernanceRelevanceTokenRouter(
    hidden_size=64, bottleneck_size=32, topk_ratio=.18,
    window_sizes=(2, 4, 8), base_window_size=4,
)
tokens = torch.randn(1, 16 * 16, 64)
out = model(tokens, grid_hw=(16, 16))
assert out.selected_token_bboxes.shape[0] == 1
boxes = torch.tensor([[.1, .1, .4, .4], [.2, .2, .6, .6]])
targets = boxes_to_window_targets(boxes, (16, 16), 4)
assert targets.shape == (16,) and torch.isfinite(targets).all()
assert targets.min() >= 0 and targets.max() <= 1
print('PASS: adaptive multiscale CPU forward and bbox-to-window targets.')
