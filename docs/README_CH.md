# vmaf-enhanced-encoding

一个用 Python 构建的内容感知视频编码优化器。它接收源视频，检测镜头边界，对每个镜头执行带 VMAF 质量测量的 CRF 扫描，为每个场景选择最优编码参数，并训练一个学习型率失真（RD）模型，根据内容复杂度特征预测最优 CRF —— 无需反复试编码。

本项目从零实现，旨在探索 Netflix 及其他公司用于逐标题（per-title）和逐镜头（per-shot）自适应编码的架构。

---

## 功能概述

标准视频编码会对整部片子统一使用固定的码率或 CRF。这会在简单场景上浪费码率，而在复杂场景上又分配不足。本项目按镜头调整编码参数：

```
源视频
    │
    ├── PySceneDetect → 镜头边界
    │
    └── 逐分块 Oracle 扫描  [vmaf_enhanced/optimizer]
            ├── 多路 CRF 扫描（并行编码器，单次解码）
            ├── 每个 lane 的环内 VMAF 测量（无需单独测量）
            │     （HDR：PQ→线性→BT.709 归一化）
            ├── 最优 CRF 选择（首个超过 VMAF 目标的值）
            └── 按最优参数进行最终编码
                    │
                    ├── 拼接后的输出视频
                    ├── 逐分块结果 CSV
                    ├── 训练记录（JSONL）
                    └── 运行清单（来源追溯）

训练记录（跨多个标题累积）
    │
    └── RDCurveModel.fit()
            ├── 为每个分块拟合 RD 曲线
            ├── 提取内容特征（SI、TI、亮度、亮度范围）
            └── OLS 回归：特征 → 曲线参数
                    │
                    └── 推理：在几秒内预测最优 CRF
                            （替代数小时的试编码）
                                    │
                                    └── LadderGenerator  [vmaf_enhanced/ladder]
                                            ├── RD 曲面预测
                                            │     （分辨率 × CRF 值）
                                            ├── 帕累托前沿 → 最优档位
                                            ├── 每个档位的逐镜头 CRF
                                            ├── HLS master.m3u8
                                            ├── DASH manifest.mpd
                                            └── --encode：多路编码
                                                  所有档位 × 所有分块
```

**四种运行模式：**

**标准流水线** — 对整个源视频在多个码率或 CRF 值下编码，测量每个点的 VMAF/PSNR/SSIM，生成率失真曲线和 CSV。

**Dynamic Optimizer（Oracle 模式）** — 逐镜头 CRF 扫描并通过多路并行编码和环内 VMAF 选择最优参数。为学习控制器生成训练数据。

**学习控制器** — 使用训练好的 `RDCurveModel` 根据内容特征预测最优 CRF，无需完整扫描。包含基于拉格朗日优化的 `TitleBudgetAllocator`，用于在分块之间分配标题级码率预算。

**码率阶梯生成器** — 从训练好的模型生成内容自适应 ABR 码率阶梯。预测所有分辨率与 CRF 值组合的完整 RD 曲面，通过帕累托前沿分析找到最优工作点，并生成 HLS 和 DASH 清单。可选的 `--encode` 标志会使用多路并行编码对全部 rendition 进行编码，并封装为可播放的纯视频 HLS/DASH 输出。

---

## 关键工程实现

### 逐镜头优化

核心洞察是：编码难度在整部片子中并不均匀。一个静态访谈场景在 CRF 26 时就能达到 VMAF 93。而 LED 屏或人群场景即使在 CRF 16 时也可能达不到 VMAF 93。对两者使用统一编码参数，会在访谈场景上浪费码率，同时在复杂场景上质量不足。

PySceneDetect 识别镜头边界。每个分块都会独立执行 CRF 扫描并测量 VMAF。系统为每个分块选择满足质量目标的最低码率对应的最优 CRF。编码器上下文系统会在每个分块边界前提供预卷（pre-roll）帧，避免编码器在每个切点处冷启动。

### HDR VMAF 归一化

在 HDR 内容上测量 VMAF 有两种方法：

**1. HDR 专用 VMAF 模型** — Netflix 开发了基于 HDR 内容训练、可直接在 PQ 域工作的 VMAF 模型。libvmaf 附带的 `vmaf_4k_v0.6.1` 模型提高了 4K 精度，但本质上仍是基于 SDR 训练的模型。Netflix 内部使用的专用 HDR VMAF 模型可直接对照 PQ 编码的参考进行评分而无需色调映射，但它不属于标准公开发布的 libvmaf。

**2. PQ→BT.709 归一化（本流水线）** — 在现有 libvmaf 发行版条件下最容易获得的方案。在运行标准 VMAF 模型之前，先将源视频和编码文件从 PQ 色调映射到显示参考的 BT.709 信号：

```
检测到源 TRC：smpte2084（PQ）
→ FFmpeg 滤镜：zscale=transfer=linear:npl=203,format=yuv444p10le,
               zscale=transfer=bt709,format=yuv420p
→ 在色调映射后的 BT.709 信号上运行 VMAF
→ 分数具有感知意义且内部一致
```

这种归一化方法产生的分数，用于比较同一源视频的不同编码时是可靠的，但不能与 SDR VMAF 分数直接比较 —— 归一化 HDR 内容上的 VMAF 93 与原生 SDR 内容上的 VMAF 93 并不等价。运行清单会记录使用了哪种方法，以免结果被歧义地解读。

流水线通过 `color_transfer` 元数据（`smpte2084`、`arib-std-b67`）自动检测 HDR 并启用归一化。HDR 归一化设置会显式传递到逐分块处理流程中 —— 流拷贝的分块文件常常会丢失 `color_trc` 元数据，导致 `_auto_configure_metrics` 中的重新探测在运行中途静默关闭归一化。这是一个已被诊断并修复的生产环境 bug。

### 内容特征提取

逐分块内容特征通过 FFmpeg 的 `signalstats` 滤镜配合 `metadata=mode=print` 输出提取（FFmpeg 7+ 需要这种方式，因为逐帧统计从 stderr 迁移到了元数据 side-data 机制）：

| 特征 | 描述 | 信号含义 |
|---|---|---|
| SI（Spatial Information） | 亮度通道上的 Sobel 边缘幅度均值 | 结构复杂度 |
| TI（Temporal Information） | 帧间亮度差的均值 | 运动复杂度 |
| 平均亮度 | 帧亮度平均值 | 照明特性 |
| 亮度范围 | 每帧最大亮度 − 最小亮度 | 对比度 / HDR 范围 |

这些特征被送入 `RDCurveModel` 回归 —— 模型从这四个数值中学习预测新内容的 RD 曲线形状，从而实现无需试编码的快速推理。

### 多路并行编码与环内 VMAF

Meta 在 2026 年 3 月的工程博客中描述了两个已经进入 FFmpeg 8.0 上游的特性，此前它们只存在于内部 fork 中，本流水线实现了这两项特性：

**多路并行编码** — 不再按顺序逐个编码 CRF 变体，而是由单个 FFmpeg 滤镜图从一次解码分发到 N 个并行编码器实例。对于 7 点 CRF 扫描，这大约将总解码开销降低 7 倍。

```
输入 → split=7 ─┬─ 编码器[CRF 16] → output_crf16.mp4
                ├─ 编码器[CRF 18] → output_crf18.mp4
                ├─ 编码器[CRF 20] → output_crf20.mp4
                ├─ 编码器[CRF 22] → output_crf22.mp4
                ├─ 编码器[CRF 24] → output_crf24.mp4
                ├─ 编码器[CRF 26] → output_crf26.mp4
                └─ 编码器[CRF 28] → output_crf28.mp4
```

**环内 VMAF 测量** — 在每个编码器 lane 之后插入一个解码器，并将其输出与编码前的参考帧比较。VMAF 分数作为编码的副产品逐 lane 产生，完全消除了单独的测量过程。对于 7 点 CRF 扫描，这将 14 次 FFmpeg 调用（7 次编码 + 7 次 VMAF 测量）替换为单条命令。

```
输入 → split=14 ─┬─ 编码器[CRF 16] ─┬─ output_crf16.mp4
                 │                   └─ 解码 → [dist][ref] → libvmaf → vmaf_crf16.json
                 ├─ 编码器[CRF 18] ─┬─ output_crf18.mp4
                 │                  └─ 解码 → [dist][ref] → libvmaf → vmaf_crf18.json
                 └─ ...
```

对于 HDR 源，在进入 libvmaf 之前会对解码后的失真输出和参考分支同时内联应用 PQ→线性→BT.709 归一化链，与现有 HDR 测量行为完全一致。该功能需要 FFmpeg 7.1+（CLI loopback decoder `-dec` / `[dec:N]` 以及 filtergraph chaining）；旧版本会优雅降级为多路编码 + 顺序 VMAF 测量。同一套多路编码器驱动标准扫描、Dynamic Optimizer 的逐分块扫描以及阶梯生成器的 `--encode`。

`LaneSpec` dataclass 提供 Oracle 扫描逻辑与编码器之间的接口 —— 包含 CRF 或码率、输出路径、可选的 VMAF 日志路径、可选的分辨率覆盖。所有现有的质量参数、预设、像素格式和色彩元数据辅助函数均被复用。

### 内容自适应码率阶梯

`vmaf_enhanced.ladder` 从训练好的 `RDCurveModel` 生成逐标题 ABR 阶梯：

**RD 曲面预测** — 在所有请求的 rendition 分辨率和 CRF 值上预测完整的（分辨率, CRF）→（VMAF, 码率）曲面。分辨率缩放使用内容感知启发式：复杂内容（高 SI）在降分辨率时质量下降比简单内容更多，而低分辨率编码器获得与 `scale^1.5` 成比例的码率优惠。

**帕累托前沿选择** — 找到 RD 曲面的帕累托最优前沿 —— 即不存在其他工作点能以更低码率提供更高 VMAF 的工作点集合。这些是唯一值得作为阶梯档位考虑的工作点。

**每个档位的逐镜头 CRF** — 每个档位使用来自 RDCurveModel 的逐镜头 CRF 分配，而非固定 CRF。在第 4 档（720p，目标 VMAF 85）内，简单的访谈镜头可能使用 CRF 26，而人群场景使用 CRF 18 —— 两者针对一致的感知质量，而非恒定码率。

**清单生成** — 生成符合标准的 HLS `master.m3u8`，带有正确的 `BANDWIDTH`、`AVERAGE-BANDWIDTH`、`RESOLUTION` 和 `CODECS` 属性；以及 DASH `manifest.mpd`，每个档位对应一个 `AdaptationSet` / `Representation` 结构。

**多路阶梯编码** — `--encode` 标志使用 `encode_multilane_with_vmaf()` 对所有 rendition 进行编码。每个分块在单次 FFmpeg 调用中跨所有档位同时编码，并逐档位测量 VMAF。

`RDCurveModel` 为每个分块的 Oracle 扫描数据拟合两条参数曲线：
- VMAF 关于 CRF 的函数
- log(码率) 关于 CRF 的函数

OLS 回归将特征向量 `[SI, TI, mean_luma, luma_range, duration]` 映射到曲线参数。在推理时，模型接收内容特征并求解能产生目标 VMAF 的 CRF。

`TitleBudgetAllocator` 使用拉格朗日乘子优化，在分块之间分配标题级码率预算，以最大化整体 VMAF —— 将更多码率花在更需要的内容上。

### 运行清单

每次流水线运行都会在输出目录写入 `run_manifest.json`，记录：
- 完整命令行
- 源技术元数据（分辨率、fps、编解码器、色彩 TRC、HDR 元数据）
- HDR 归一化决策及原因
- 工具版本（FFmpeg、libvmaf 构建字符串）
- 流水线的 Git 哈希
- 逐分块质量摘要
- 质量告警（VMAF < 40、码率 > 50 Mbps）

这直接类比于档案保存领域的 PREMIS 事件记录 —— 为每个编码决策提供完整的来源追溯。

### 源文件校验

任何处理开始前都会自动执行预检校验：
- 文件可访问性和视频流存在性
- 时长是否足够（< 60 秒会告警）
- 分辨率是否足够（< 720p 会告警）
- 编解码器/码率分析 —— 检测伪装成母版的交付编码（H.264 < 30 Mbps 会触发告警；ProRes/DNxHD 静默通过）
- HDR 元数据完整性检查

使用 `--validate` 只运行校验而不编码：

```bash
python3 -m vmaf_enhanced pipeline source.mov --validate
```

---

## 安装

```bash
git clone https://github.com/adjistk/vmaf-enhanced-encoding.git
cd vmaf-enhanced-encoding
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**必需：**
- Python 3.10+
- 包含 libvmaf 的 FFmpeg（macOS 上使用 `brew install ffmpeg-full`，或从源码构建并启用 `--enable-libvmaf`）
- libvmaf 2.x 或 3.x
- 来自 `requirements.txt` 的 Python 包：`numpy`、`matplotlib`、`scenedetect` + `opencv-python`
  （PySceneDetect 和 OpenCV 在运行时是可选的 —— 如果缺失，流水线会回退到 FFmpeg
  镜头检测，并跳过 RD 图表）

**可选：**
- `torch` / HuggingFace `transformers` —— 用于未来的 CNN/Transformer 特征提取

验证你的 FFmpeg 是否包含 libvmaf：

```bash
ffmpeg -filters | grep vmaf
```

---

## 使用

### 标准流水线 — 码率或 CRF 扫描

```bash
# 对整个源视频进行码率扫描
python3 -m vmaf_enhanced pipeline source.mov --output-dir ./results

# CRF 扫描
python3 -m vmaf_enhanced pipeline source.mov \
  --crfs 18 20 22 24 26 28 \
  --output-dir ./results

# 指定编解码器
python3 -m vmaf_enhanced pipeline source.mov \
  --codec libx265 \
  --crfs 18 20 22 24 26 28 \
  --output-dir ./results
```

### Dynamic Optimizer — Oracle 模式，生成训练数据

```bash
# SDR 源
python3 -m vmaf_enhanced pipeline source.mov \
  --dynamic-optimizer \
  --detector pyscenedetect \
  --crfs 16 18 20 22 24 26 28 \
  --codec libx264 \
  --preset medium \
  --jobs 2 \
  --export-training-data records.jsonl \
  --output-dir ./eval_output/$(basename source.mov .mov)

# HDR 源（自动检测，无需额外标志）
python3 -m vmaf_enhanced pipeline hdr_source.mp4 \
  --dynamic-optimizer \
  --detector pyscenedetect \
  --crfs 16 18 20 22 24 26 28 \
  --codec libx265 \
  --jobs 2 \
  --export-training-data records.jsonl \
  --output-dir ./eval_output/hdr_clip
```

跨多个片段运行 —— 记录会累积到同一个 JSONL 文件中：

```bash
for clip in ./masters/*.mov; do
  python3 -m vmaf_enhanced pipeline "$clip" \
    --dynamic-optimizer \
    --detector pyscenedetect \
    --crfs 16 18 20 22 24 26 28 \
    --codec libx264 \
    --jobs 2 \
    --export-training-data records.jsonl \
    --output-dir "./eval_output/$(basename "$clip" .mov)"
done
```

注意：训练特征（SI/TI/luma）在 5 fps、最大宽度 640 px 的分析流上计算，并从原片按精确逻辑分块窗口解码，与 learned controller / ladder 推理口径一致。旧版本导出的 `records.jsonl` 使用不同的特征数值，重新训练前请先重新导出训练数据。

### 训练 RD 模型

```bash
python3 -m vmaf_enhanced pipeline placeholder.mov \
  --train-model model.json \
  --training-data records.jsonl
```

### 学习控制器 — 无需完整扫描的快速推理

```bash
python3 -m vmaf_enhanced pipeline source.mov \
  --model-path model.json \
  --vmaf-target 93 \
  --output-dir ./results

# 使用标题级码率预算（拉格朗日分配）
python3 -m vmaf_enhanced pipeline source.mov \
  --model-path model.json \
  --bit-budget-kbps 3000 \
  --output-dir ./results
```

### 码率阶梯生成器 — 内容自适应 ABR 阶梯

```bash
# 从训练好的模型生成阶梯（仅预测，不编码）
python3 -m vmaf_enhanced ladder source.mov \
  --model model.json \
  --output-dir ./ladder_output

# 自定义分辨率集合和 VMAF 目标
python3 -m vmaf_enhanced ladder source.mov \
  --model model.json \
  --resolutions 360 540 720 1080 \
  --vmaf-targets 65 75 85 92 95 \
  --output-dir ./ladder_output

# 生成并编码所有 rendition（多路并行）
python3 -m vmaf_enhanced ladder source.mov \
  --model model.json \
  --resolutions 360 540 720 1080 \
  --encode \
  --output-dir ./ladder_output
```

输出：`ladder.json`（包含逐分块 CRF 分配的档位定义）、`master.m3u8`（HLS）、`manifest.mpd`（DASH），以及每个档位的媒体播放列表。启用 `--encode` 后会用可播放的纯视频 fMP4 HLS/DASH 分片和实测码率替换占位清单。

### 绘制 RD 曲线

```bash
# 单次运行
python3 -m vmaf_enhanced plot-rd eval_output/results.csv -o graphs/

# 编解码器对比叠加
python3 -m vmaf_enhanced plot-rd h264_results.csv \
  --compare h265_results.csv av1_results.csv \
  --labels "H.264" "H.265" "AV1" \
  -o graphs/

# 带 BD-rate 表
python3 -m vmaf_enhanced plot-rd h264_results.csv \
  --compare h265_results.csv \
  --labels "H.264 (baseline)" "H.265" \
  --bd-rate \
  -o graphs/
```

---

## 源素材要求

Oracle 测量的是从母版到交付编码的质量损失。源文件必须是高质量母版，而不是被二次编码的交付成品。

| 编解码器 | 典型码率 | 适用性 |
|---|---|---|
| ProRes 422 / 4444 | 80–220 Mbps | 极佳 |
| DNxHD / DNxHR | 60–175 Mbps | 极佳 |
| 未压缩 / FFV1 | 不定 | 极佳 |
| H.264，50+ Mbps | 高 | 可接受 |
| H.264，< 20 Mbps | 低 | 较差 —— 交付编码 |

如果源文件看起来像交付编码，`--validate` 会发出警告。像 `tears_of_steel.mov` 这样 6 Mbps 的 H.264 片段，其 VMAF 分数会在 20-40 之间 —— 这测量的是“编码对编码”，而不是“母版对交付”。

---

## 输出文件

每次流水线运行会在 `--output-dir` 中生成：

| 文件 | 描述 |
|---|---|
| `results.csv` | 汇总质量结果 |
| `chunks_results.csv` | 逐分块指标（Dynamic Optimizer） |
| `run_manifest.json` | 完整来源追溯记录 |
| `records.jsonl` | RDCurveModel 的训练记录（使用 `--export-training-data`） |
| `rd_curves.png` | 率失真曲线图 |
| `*_dynamic_optimized.mp4` | 最终拼接输出（Dynamic Optimizer） |

阶梯生成器会在 `--output-dir` 中生成：

| 文件 | 描述 |
|---|---|
| `ladder.json` | 包含逐分块 CRF 分配的档位定义 |
| `master.m3u8` | HLS 主播放列表 |
| `manifest.mpd` | DASH MPD |
| `{rung_label}/media.m3u8` | 每个档位的 HLS 媒体播放列表（`--encode` 前为占位，之后为真实 fMP4 播放列表） |
| `{rung_label}/chunk_NNNN.mp4` | 每个档位帧精确的编码分块（使用 `--encode`） |
| `{rung_label}/vmaf_NNNN.json` | 每个档位的逐分块 VMAF 日志（使用 `--encode`） |

---

## 配置参考

| 参数 | 默认值 | 描述 |
|---|---|---|
| `--codec` | `libx264` | 编码编解码器 |
| `--preset` | `medium` | 编码器预设 |
| `--crfs` | — | CRF 扫描值（覆盖 `--bitrates`） |
| `--bitrates` | 200–8000 kbps | 码率扫描值 |
| `--jobs` | 2 | 并行分块扫描数 |
| `--hw-encoder-jobs` | 1 | 非 NVENC 后端的并发硬件编码进程数上限；VideoToolbox 可实验性尝试 2 |
| `--decode-accel` | `auto` | 独立于 `--hw-accel` 的解码后端：`auto` 跟随编码后端硬件解码，`cpu` 强制 CPU 软解 |
| `--vmaf-target` | 93.0 | 最优选择所需的 VMAF 下限 |
| `--detector` | `ffmpeg` | 场景检测器：`ffmpeg` 或 `pyscenedetect` |
| `--scene-threshold` | 27.0 | 检测灵敏度 |
| `--min-chunk-duration` | 2.0s | 最小分块长度 |
| `--encoder-context` | 2.0s | 编码器预热用的预卷上下文（设为 `0` 可关闭预卷和 trim 校验以加速） |
| `--hdr-vmaf-normalise` | auto | 强制启用 HDR VMAF 归一化 |
| `--validate` | — | 校验源文件后退出 |
| `--export-training-data` | — | 累积 Oracle 训练记录的路径 |

---

## 硬件加速

```bash
# Apple VideoToolbox（macOS）
python3 -m vmaf_enhanced pipeline source.mov --hw-accel videotoolbox

# NVIDIA NVENC
python3 -m vmaf_enhanced pipeline source.mov --hw-accel nvenc

# Intel QSV
python3 -m vmaf_enhanced pipeline source.mov --hw-accel qsv

# NVIDIA NVENC 编码 + CPU 软解（把 GPU 留给 NVENC 与 CUDA VMAF）
python3 -m vmaf_enhanced pipeline source.mov --hw-accel nvenc --decode-accel cpu
```

注意：硬件编码器产生的 RD 特性与软件编码器不同。不要在同一个训练数据集中混用硬件和软件 Oracle 运行。

VideoToolbox 并发说明（Apple M1 Pro，8 核，1080p H.264）：默认 `--hw-encoder-jobs 1` 让硬件编码保持串行。提高到 `2` 可以重叠最终编码与下一分块的 7-lane sweep，减少 CPU 空档，但并发的 sweep/最终编码会争用媒体引擎（并发编码耗时约慢 1.7–2 倍），在 240s 限时测试中完成帧数并无提升。因此保持默认值 1；`--hw-encoder-jobs 2 --jobs 3` 仅建议在长片上自行实验。纯性能测试可加 `--encoder-context 0` 关闭 2s 预卷与 trim 校验。

---

## 与业界方法的关系

Netflix 的逐标题编码（2015）和逐镜头编码（2018）确立了按内容优化编码参数可以显著降低同等质量下的码率 —— 公开结果中为 20-50%。本流水线的 Oracle 模式实现了相同的核心理念：通过测量找到每个镜头的最优编码参数，然后应用它们。

学习控制器通过用快速内容分析过程替代昂贵的逐镜头扫描来扩展这一思路 —— 这是在规模化场景中让逐镜头优化切实可行的方式，因为对每个标题的每个分块执行完整 CRF 扫描在经济上不可行。

Meta 在 2026 年 3 月关于 FFmpeg 的工程博客中描述了他们团队帮助合入 FFmpeg 7.0/8.0 的两个特性：多线程多路编码和环内实时质量指标。本项目的这两个特性均已实现。多路编码器在所有 CRF 变体之间共享一次解码；环内 VMAF 在每个编码器之后插入解码器以在不单独测量的情况下衡量质量。它们共同实现了与 Meta 每天处理十亿以上视频上传所用的相同效率架构。

内容特征提取（SI、TI、亮度、亮度范围）构成了当前模型的基础。自然的扩展方向是更丰富的特征表示 —— 来自预训练视觉模型的 CNN 嵌入、视频 Transformer 特征 —— 用以捕捉 SI 和 TI 无法区分的复杂度属性，尤其是胶片颗粒与结构化纹理、可预测运动与混乱运动之间的区别。CLIP 嵌入是一个近期可实施的升级，可提高当前线性模型失效的边界情况下的预测精度。

---

## 背景

本项目源于管理广播媒体档案的视频入库流水线的工作。在编码异构档案内容时 —— 从原始演播室素材到退化的现场录制 —— 统一编码参数的局限性变得非常具体。逐镜头质量测量和自适应编码对于 50,000 小时的档案数字化任务，与对于流媒体平台的标题目录同样重要。

---

## 许可证

MIT
