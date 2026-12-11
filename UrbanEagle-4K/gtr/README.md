# GTR core implementation

| File | Purpose |
|---|---|
| `event_bbox_dataset.py` | Image/box loading and box-to-window target construction |
| `gtr_router.py` | Base router, shared spatial operations, and single-scale control |
| `m_scale_enhan_gtr_router.py` | Adaptive multiscale router and budget-adaptive variant |
| `training_utils.py` | Shared data loading, routing loss, metrics, splitting, and distributed utilities |
| `train_gtr_qwen_router_only.py` | Qwen-based router training |
| `train_gtr_siglip_router_only.py` | SigLIP-based router training |
| `checkpoint_utils.py` | Qwen router-only checkpoint loading |
| `precompute_gtr_mask_event_test.py` | Batch generation of Qwen-based mask evidence |

The default training architecture is `adaptive_multiscale`. The `single` control and `budget_adaptive_multiscale` variant remain available for existing experiments. Legacy `multiscale` and event-classification-head checkpoints are not supported by this streamlined release.

The loss, data augmentation, metrics, and train/validation splitting routines were extracted without changing their implementations. Checkpoints must come from trusted sources. Training and inference require separately prepared image data and pretrained visual encoder weights.
