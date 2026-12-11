"""Load trusted Qwen router-only checkpoints for mask-evidence generation."""
from pathlib import Path
import torch
import torch.nn as nn
from train_gtr_qwen_router_only import QwenVisionGTRRouterOnly


def load_qwen_gtr(
    checkpoint_path: str | Path,
    device: torch.device,
    router_type_override: str | None = None,
) -> tuple[nn.Module, dict]:
    # Training checkpoints include Python metadata: only load trusted files.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = checkpoint["args"]
    router_type = router_type_override or args.get("router_type", "single")
    if "event_head" in checkpoint:
        raise ValueError("Legacy event-head checkpoints are not supported by this router-only release.")
    if router_type not in {"single", "adaptive_multiscale", "budget_adaptive_multiscale"}:
        raise ValueError(f"Unsupported router type: {router_type}")
    model = QwenVisionGTRRouterOnly(
        model_path=args["model_path"],
        window_size=int(args.get("window_size", 4)),
        window_sizes=tuple(int(v.strip()) for v in args.get("window_sizes", "2,4,8").split(",") if v.strip()),
        topk_ratio=float(args.get("topk_ratio", 0.15)),
        bottleneck_size=int(args.get("bottleneck_size", 256)),
        freeze_vision=True,
        torch_dtype=args.get("torch_dtype", "bfloat16"),
        router_type=router_type,
        budget_min_ratio=float(args.get("budget_min_ratio", 0.03)),
        budget_max_ratio=float(args.get("budget_max_ratio", 0.30)),
    )
    gtr_state = checkpoint["gtr"]
    has_enhancer = any(key.startswith("enhancer.") for key in gtr_state)
    load_result = model.gtr.load_state_dict(gtr_state, strict=has_enhancer)
    if not has_enhancer and load_result.unexpected_keys:
        raise RuntimeError(f"Unexpected GTR keys: {load_result.unexpected_keys}")
    checkpoint["args"]["router_type"] = router_type
    model.to(device).eval()
    return model, checkpoint
