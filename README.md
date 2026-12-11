<div align="center">

# UrbanEagle-4K

### A Hierarchical Benchmark with Visual Evidence Routing<br>for Low-Altitude Urban Governance

**6,510 UAV Images · 13,261 QA Pairs · Two Layers · Six Tasks**

[Overview](#overview) · [Benchmark](#benchmark) · [Data](#data) · [Quick Start](#quick-start) · [Method](#gtr) · [Citation](#citation) · [中文](README_zh.md)

</div>


## Overview

**UrbanEagle-4K** establishes a hierarchical evaluation framework for real-world low-altitude urban inspection, spanning **urban visual perception** and **urban governance semantic interpretation**. Moving beyond isolated visual tasks and visually salient events, it emphasizes small, sparse, and scale-varying governance evidence embedded in complex urban scenes. The benchmark systematically assesses multimodal models from observation-condition assessment and visual-element recognition to urban functional attribution and event analysis, providing a unified testbed for fine-grained perception and evidence-driven reasoning.

Governance-related events in high-resolution UAV imagery are often small and sparsely distributed, making their visual evidence easy to overlook amid complex backgrounds. Routine inspection also requires discovering potential governance issues, beyond searching for a specified target. We therefore propose the **Governance-Relevant Token Router (GTR)**, an image-only module that adaptively selects governance-relevant regions across multiple spatial scales, highlighting key evidence for downstream multimodal large language models (MLLMs).

This repository provides the benchmark QA annotations, event-region bounding boxes, and GTR architecture and training code.

- **Real-world, high-resolution observations.** 6,510 low-altitude UAV images, averaging approximately 4K × 3K, preserve fine-grained scene information for urban inspection.
- **Two layers, six tasks, one evaluation framework.** 13,261 single- and multiple-answer QA pairs support task-level and overall assessment of visual perception and governance interpretation.
- **Event-centric spatial evidence.** 3,000+ event-region bounding boxes support localization evaluation and supervised evidence routing.
- **Target-free, multi-scale evidence guidance.** GTR adaptively selects relevant regions and pairs mask evidence with the original image, improving access to local evidence while preserving global context without changing downstream model architectures.

## Benchmark

<p align="center">
  <img src="docs/figures/2_benchmark2.jpg" width="100%" alt="UrbanEagle-4K: two-layer hierarchy and six evaluation tasks">
</p>

UrbanEagle-4K organizes evaluation by increasing semantic abstraction: the **Urban Visual Perception** layer assesses observation conditions, text, objects, and scenes; the **Urban Governance Semantic Interpretation** layer examines whether models can integrate those cues to infer urban functions and analyze governance events. Together, these layers assess the progression from recognizing image content to understanding its significance for urban governance.

| Layer | Task | Focus | QA Pairs |
|---|---|---|---:|
| Urban Visual Perception | Observation Condition Understanding | Weather, illumination, image quality, and viewpoint adjustment | 1,042 |
| Urban Visual Perception | Text-aware Understanding | Localized text reading and semantic categorization | 812 |
| Urban Visual Perception | Object-aware Understanding | Object presence, recognition, counting, and localization | 2,637 |
| Urban Visual Perception | Scene-aware Understanding | Scene categories and scene-related visual cues | 4,418 |
| Urban Governance Semantic Interpretation | Functional Role Attribution | Urban functions supported by visual evidence | 2,227 |
| Urban Governance Semantic Interpretation | Event Analysis | Governance events and their contextual evidence | 2,125 |
| | **Total** | | **13,261** |

Additional images are provided for users to design their own questions and extend the benchmark.

### Annotation pipeline

The benchmark follows a five-stage, task-aware annotation workflow. Images are first assigned to evaluation dimensions according to their dominant visual content, and experts annotate event-centric regions with appropriate context. Qwen2.5-VL-7B-Instruct then produces candidate QA using task-specific templates, while rule-based conversion turns region coordinates, event labels, and associated annotations into structured QA. Finally, domain experts review question relevance, answer correctness, distractor plausibility, event validity, and language quality. Model-assisted generation improves efficiency; human review determines the final annotations.

<p align="center">
  <img src="docs/figures/3_benchmark_pipeline.jpg" width="100%" alt="UrbanEagle-4K data collection and annotation pipeline">
</p>

## Data

QA annotations are available in both **JSON** and **TSV** formats. **The full dataset release is coming soon.** We are finalizing the release package containing images, QA annotations, and event-region bounding boxes. Download links will be added here once it is ready.

In the meantime, readers may refer to the [original data pool (LowAltitude-Multimodal-Dataset)](https://github.com/JennyZhang0810/LowAltitude-Multimodal-Dataset). The forthcoming curated release will define the official UrbanEagle-4K evaluation data and splits.

| Resource | Description |
|---|---|
| Full benchmark (JSON / TSV) | All six tasks and 13,261 QA pairs |
| Per-task annotations | Individual task files |
| GTR evaluation set (JSON / TSV) | 423 event-analysis QA pairs on 307 image entries |
| Event boxes | Normalized bounding-box annotations for evidence routing |
| GTR image splits | Training, validation, and test memberships |
| Full dataset download | **Coming soon** |

## Quick Start

We use [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) for multimodal model evaluation. The following example connects UrbanEagle-4K to its local custom-MCQ interface and evaluates Qwen2.5-VL-7B across all six tasks.

### 1. Prepare data and environment

`data/benchmark_full.json` contains all 13,261 QA pairs; `data/tasks/` provides per-task exports. Each record includes a question, options A–D, ground-truth answers, and a relative image path. The separate `data/gtr_test423.json` is for GTR event-analysis evaluation, not a replacement for the full benchmark.

The following evaluation steps require the dataset release (**coming soon**). Once available, follow the accompanying extraction instructions and place `images/` and `data/` at this repository's root.

Follow VLMEvalKit's installation instructions for compatible Python, PyTorch/CUDA, and model dependencies, then install the platform:

```bash
git clone https://github.com/open-compass/VLMEvalKit.git
cd VLMEvalKit
pip install -e .
```

### 2. Export local evaluation files

Replace the paths below. The exporter creates unique per-file indices, resolves image paths for your machine, and sets `category` to the task identifier for task-level reporting. It leaves the source annotations unchanged.

```bash
export URBANEAGLE_ROOT="/path/to/UrbanEagle-4K"
export LMUData="/path/to/LMUData"
python "$URBANEAGLE_ROOT/scripts/prepare_vlmevalkit.py" \
  --root "$URBANEAGLE_ROOT" --output-dir "$LMUData"
```

This creates `UrbanEagle4K_full.tsv`, six `UrbanEagle4K_<task>.tsv` files, and `UrbanEagle4K_gtr_test423.tsv`. Keep `LMUData` set to this directory during evaluation.

### 3. Evaluate a model

From the VLMEvalKit repository root, run the following after preparing the model weights or configuring their location according to VLMEvalKit's model instructions:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --data UrbanEagle4K_full \
  --model Qwen2.5-VL-7B-Instruct \
  --judge exact_matching \
  --work-dir ./outputs/UrbanEagle4K
```

Replace `--model` with another model supported by your installed version. To evaluate one task, use a dataset such as `UrbanEagle4K_event_analysis`. Predictions and scoring artifacts are saved under `--work-dir`.

Model inputs consist of images, questions, and options—not answers, category labels, or GT boxes. Accuracy uses exact matching of the final option set, with overall accuracy computed over all QA pairs. **Multiple-answer questions are included:** verify that your evaluator supports option-set matching rather than extracting only one letter. This is a general integration example; prompts, image preprocessing, and answer parsing vary across VLMEvalKit versions and should be aligned separately for strict paper-result reproduction.

## GTR

**GTR** selects compact spatial evidence from an image without requiring a target-specific query. It scores visual windows at multiple scales, adaptively combines their relevance estimates, and retains selected regions as a mask evidence image. A downstream MLLM receives **the original image together with the evidence image**, preserving global context while highlighting relevant local regions.

<p align="center">
  <img src="docs/figures/4_GTR_method.jpg" width="100%" alt="GTR multiscale evidence routing framework">
</p>

The implementation supports **Qwen-based** and **SigLIP-based** visual encoders. The main configuration uses window sizes `2, 4, 8` and an `18%` selection budget.

### Train a Qwen-based router

```bash
python scripts/materialize_event_data.py

CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --encoder qwen \
  --data-root "$PWD/event_data/train" \
  --model-path "/path/to/Qwen2.5-VL-7B-Instruct" \
  --output-dir "$PWD/checkpoints/qwen"
```

### Generate mask evidence

After training, generate mask evidence for the event test images:

```bash
python gtr/precompute_gtr_mask_event_test.py \
  --checkpoint checkpoints/qwen/best.pt \
  --data-root event_data/test \
  --topk-ratio 0.18
```


## Repository Structure

```text
UrbanEagle-4K/
├── data/           # QA annotations, event boxes, and split manifests
├── images/         # Dataset images (download coming soon)
├── gtr/            # Router architectures and training/inference code
├── configs/        # Qwen-based and SigLIP-based training configurations
├── scripts/        # Data preparation, training, and validation utilities
└── docs/           # Documentation and paper figures
```

## Citation

If you use UrbanEagle-4K or GTR in your research, please cite our paper:

```bibtex
@inproceedings{zhang2027urbaneagle,
  title={UrbanEagle-4K: A Hierarchical Benchmark with Visual Evidence Routing for Low-Altitude Urban Governance},
  author={Zhang, Yangming and Zhang, Jiening and Wu, Yuchen and Qiu, Zhihao and Li, Tianyu and Wang, Guoqing and Wang, Peng},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

The GTR source code is released under the MIT License. See [LICENSE](LICENSE) for details.

This license applies only to the GTR source code, not to the benchmark data, QA annotations, bounding-box annotations, original images, or paper figures. Their licensing terms will be addressed separately. Third-party code, models, and dependencies remain subject to their respective licenses.

## Acknowledgements

We thank the teams behind the open-source multimodal models used in this work, including [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), as well as [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) for its evaluation framework. Their open-source contributions provide valuable support for this research.
