<div align="center">

# UrbanEagle-4K

### 面向低空城市治理的层次化多模态评测基准与视觉证据路由

**6,510 张 UAV 图像 · 13,261 道 QA · 两层任务体系 · 六个评测任务**

[项目介绍](#项目介绍) · [Benchmark](#benchmark) · [数据获取](#数据获取) · [快速开始](#快速开始) · [方法](#gtr) · [引用](#引用) · [English](README.md)

</div>


## 项目介绍

**UrbanEagle-4K** 面向真实低空巡检中的城市治理理解需求，构建了由**城市视觉感知**到**城市治理语义理解**的层次化多模态评测体系。区别于以单一视觉任务或显著事件识别为主的评测设置，UrbanEagle-4K 关注复杂城市背景中小尺度、稀疏且尺度多变的治理证据，系统考察多模态大模型从观测条件判断、视觉元素识别，到城市空间功能归因与治理事件分析的能力，为研究低空场景下的细粒度感知与证据驱动推理提供统一测试平台。

高分辨率 UAV 图像中的治理事件通常尺度较小、分布稀疏，关键证据容易淹没在复杂背景中。日常巡检还需要主动发现潜在的治理问题，而不仅是查找给定目标。为此，我们提出**治理相关视觉 Token 路由器（Governance-Relevant Token Router，GTR）**，仅以图像为输入，在多个空间尺度上自适应筛选治理相关区域，突出关键证据，辅助下游模型理解与推理。

本仓库提供 benchmark 的 QA 标注、事件区域 bbox，以及 GTR 网络结构与训练代码。

- **真实低空、高分辨率观测：** 收录 6,510 张真实 UAV 图像，平均分辨率约为 4K × 3K，保留城市巡检所需的细粒度场景信息。
- **两层六任务、统一评测：** 以 13,261 道单选及多选 QA 覆盖基础视觉感知与治理语义理解，支持任务级和整体准确率分析。
- **事件级空间证据：** 提供 3,000+ 个事件区域 bbox 标注，支持证据定位评估与监督式路由学习。
- **目标无关的多尺度证据路由：** GTR 自适应选择治理相关区域，将生成的 mask evidence 与原图共同输入下游模型，无需修改其网络结构，在保留全局上下文的同时强化局部证据访问。

## Benchmark

<p align="center">
  <img src="docs/figures/2_benchmark2.jpg" width="100%" alt="UrbanEagle-4K 两层六任务体系">
</p>

UrbanEagle-4K 按语义抽象程度组织为两个递进层级：**城市视觉感知层**评测模型对观测条件、文本、目标与场景等基础视觉要素的理解；**城市治理语义理解层**进一步考察模型能否整合这些线索，推断城市空间功能并分析治理事件。两个层级共同考察模型从“看清图像内容”到“理解治理含义”的能力。

| 层级 | 任务 | 评测内容 | QA 数量 |
|---|---|---|---:|
| 城市视觉感知层 | 观测条件理解 | 天气、光照、图像质量与视角调整 | 1,042 |
| 城市视觉感知层 | 文本理解 / OCR | 局部文本识别及语义分类 | 812 |
| 城市视觉感知层 | 目标理解 | 目标存在性、识别、计数与定位 | 2,637 |
| 城市视觉感知层 | 场景理解 | 场景类别识别与相关视觉线索 | 4,418 |
| 城市治理语义理解层 | 城市功能归因 | 基于视觉证据识别城市空间功能 | 2,227 |
| 城市治理语义理解层 | 事件分析 | 治理事件识别及上下文证据理解 | 2,125 |
| | **合计** | | **13,261** |

我们额外提供部分图像，供使用者自行设计问题并扩展 benchmark。

### 标注流程

数据构建采用任务感知的五阶段半自动流程。首先，根据图像的主要视觉内容分配评测维度，由专家标注事件中心区域及必要的上下文；随后，使用 Qwen2.5-VL-7B-Instruct 按任务模板生成候选 QA，并利用规则将区域坐标、事件标签与相关标注信息转换为结构化 QA。最后，领域专家逐项审核问题相关性、答案正确性、干扰选项合理性、事件有效性及语言质量，修订存在歧义或证据不足的样本。模型辅助生成用于提高效率，最终标注由人工审核确定。

<p align="center">
  <img src="docs/figures/3_benchmark_pipeline.jpg" width="100%" alt="UrbanEagle-4K 数据构建与标注流程">
</p>

## 数据获取

QA 同时提供 **JSON** 和 **TSV** 格式。**完整数据集即将发布（Coming soon）**。我们正在整理包含图像、QA 和事件区域 bbox 标注的正式发布包，准备完成后将在此提供下载链接。

在正式发布前，可先参考[原始数据池（LowAltitude-Multimodal-Dataset）](https://github.com/JennyZhang0810/LowAltitude-Multimodal-Dataset)。UrbanEagle-4K 的正式评测数据与划分以后续发布的整理版本为准。

| 资源 | 内容 |
|---|---|
| 完整 benchmark（JSON / TSV） | 六个任务，共 13,261 道 QA |
| 分任务标注 | 各任务的独立 JSON 文件 |
| GTR 评测集（JSON / TSV） | 307 个图像条目上的 423 道事件分析 QA |
| 事件区域 bbox | 证据路由所需的归一化框标注 |
| GTR 图像划分 | 训练、验证与测试集划分 |
| 完整数据集下载 | **Coming soon（即将发布）** |

## 快速开始

我们使用 [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) 组织多模态模型评测。下面以 Qwen2.5-VL-7B 为例，说明如何将 UrbanEagle-4K 接入其本地自定义选择题接口，评测模型在六个城市治理相关任务上的表现。

### 1. 准备数据与评测环境

`data/benchmark_full.json` 包含全部 13,261 道 QA，`data/tasks/` 按任务拆分；每条记录包含问题、A–D 选项、标准答案及图像相对路径。`data/gtr_test423.json` 是独立提供的 GTR 事件分析评测版本，不用于替代完整 benchmark 测评。

以下评测步骤需在完整数据集发布后执行（**Coming soon**）。届时请按照发布包附带的解压说明准备数据，使 `images/` 与 `data/` 并列位于本仓库根目录。

按 VLMEvalKit 的安装文档配置匹配的 Python、PyTorch/CUDA 与模型依赖，并安装该平台：

```bash
git clone https://github.com/open-compass/VLMEvalKit.git
cd VLMEvalKit
pip install -e .
```

### 2. 转换为 VLMEvalKit 本地数据集

替换下面的路径后执行。导出工具为每个 TSV 生成唯一编号，将图像相对路径转换为本机绝对路径，并将任务名称设为 `category` 以支持分任务统计；原始 QA 文件不会被修改。

```bash
export URBANEAGLE_ROOT="/path/to/UrbanEagle-4K"
export LMUData="/path/to/LMUData"
python "$URBANEAGLE_ROOT/scripts/prepare_vlmevalkit.py" \
  --root "$URBANEAGLE_ROOT" --output-dir "$LMUData"
```

工具生成 `UrbanEagle4K_full.tsv`、六个 `UrbanEagle4K_<task>.tsv`，以及 `UrbanEagle4K_gtr_test423.tsv`。评测时保持 `LMUData` 环境变量指向同一目录。

### 3. 启动模型评测

在 VLMEvalKit 仓库根目录运行，并按其模型配置说明准备 Qwen2.5-VL-7B 权重或设置模型路径：

```bash
CUDA_VISIBLE_DEVICES=0 python run.py \
  --data UrbanEagle4K_full \
  --model Qwen2.5-VL-7B-Instruct \
  --judge exact_matching \
  --work-dir ./outputs/UrbanEagle4K
```

将 `--model` 替换为所用 VLMEvalKit 版本支持的模型名称，即可评测其他模型；若只测某个任务，可将 `--data` 改为例如 `UrbanEagle4K_event_analysis`。预测与评分产物保存在 `--work-dir` 中。

模型输入为图像、问题和选项，不包含标准答案、类别标签或 GT bbox。按最终选项集合精确匹配计算准确率，整体准确率以全部 QA 为分母。**数据包含多选题**：请确认所用版本的答案解析与评分器支持选项集合匹配，而非只提取单个字母。上述步骤是通用接入示例；不同版本的 prompt、图像预处理及答案解析可能不同，不能直接视为论文数值的严格复现。

## GTR

**GTR** 不依赖指定目标的查询提示，而是直接从图像中选择紧凑的空间证据。它在多个尺度上对视觉窗口评分，自适应融合相关性，并将选中的区域保留为 mask evidence。下游模型同时接收**原始图像与证据图像**，兼顾全局语义和局部信息。

<p align="center">
  <img src="docs/figures/4_GTR_method.jpg" width="100%" alt="GTR 多尺度视觉证据路由框架">
</p>

代码支持 **Qwen** 和 **SigLIP** 两种视觉编码器。主要配置使用 `2、4、8` 三种窗口尺度，选取预算为 `18%`。

### 训练 Qwen 路由器

```bash
python scripts/materialize_event_data.py

CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --encoder qwen \
  --data-root "$PWD/event_data/train" \
  --model-path "/path/to/Qwen2.5-VL-7B-Instruct" \
  --output-dir "$PWD/checkpoints/qwen"
```

请将 `--model-path` 替换为你的模型路径。

### 生成证据图像

训练后，为事件测试集生成 mask evidence：

```bash
python gtr/precompute_gtr_mask_event_test.py \
  --checkpoint checkpoints/qwen/best.pt \
  --data-root event_data/test \
  --topk-ratio 0.18
```


## 仓库结构

```text
UrbanEagle-4K/
├── data/           # QA、事件 bbox 与数据划分
├── images/         # 数据集图像（下载即将开放）
├── gtr/            # 路由器网络、训练与推理代码
├── configs/        # Qwen / SigLIP 训练配置
├── scripts/        # 数据准备、训练启动与校验工具
└── docs/           # 使用文档与论文插图
```

## 引用

如果你在研究中使用 UrbanEagle-4K 或 GTR，请引用我们的论文：

```bibtex
@inproceedings{zhang2027urbaneagle,
  title={UrbanEagle-4K: A Hierarchical Benchmark with Visual Evidence Routing for Low-Altitude Urban Governance},
  author={Zhang, Yangming and Zhang, Jiening and Wu, Yuchen and Qiu, Zhihao and Li, Tianyu and Wang, Guoqing and Wang, Peng},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## 许可证

GTR 源代码采用 MIT License 发布，详情见 [LICENSE](LICENSE)。

该许可仅适用于 GTR 源代码，不涵盖 benchmark 数据、QA 标注、bbox 标注、原始图像及论文插图；这些内容的授权条款将另行说明。第三方代码、模型和依赖仍遵循各自的许可证。

## 致谢

感谢 [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)、[LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) 等开源多模态模型的开发团队，以及 [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) 提供的评测框架。这些开源工作的贡献为本研究提供了重要支持。
