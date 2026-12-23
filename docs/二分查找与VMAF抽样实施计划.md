# 二分查找 + VMAF 抽样优化实施计划

## 摘要

本计划优化 Dynamic Optimizer（Oracle 模式）中"按 VMAF 目标为每个 chunk 选择合适 CRF"的流程，包含四项主要内容：

1. **逐 chunk 二分查找 CRF**：利用视频质量随抽象 CRF 单调变化的特性，用多路批量二分查找替代默认的逐 chunk 全量 CRF 扫描。
2. **搜索阶段 VMAF 抽样**：对 chunk 的逻辑窗口按固定 stride 抽样测 VMAF，降低 VMAF 耗时；最终成片仍全帧复测。
3. **探测失败回退与逻辑窗口处理**：二分任一轮失败时回退到"已测点复用 + 补齐剩余候选全量扫描"，并处理 `chunk_*_ref.mp4` 开头/结尾混入关键帧的问题。
4. **命名与语义明确化**：CLI 使用 `--crf-search {binary,full}`，避免 `sweep` 同时表示"内部一轮批量探测"和"全量模式"的歧义；内部保留 `sweep_results` / `run_sweep` 以兼容现有代码与导出格式。

---

## 背景与现状

### 当前逐 chunk CRF 查找流程

- `vmaf_enhanced/optimizer/dynamic.py::_process_chunk()`：
  1. `split_chunk()` 用 `-ss/-to -c copy` 从原片提取近似片段 `chunk_NNNN_ref.mp4`；
  2. 将 `chunk_cfg.reference = sweep_ref`，调用 `run_pipeline()`，按 `cfg.crfs` 一次性多路编码并测量 VMAF；
  3. `select_optimal()` 选择满足 `vmaf_target` 且码率最低的编码（内部 CRF 越大码率越低，等价于满足目标的最大 CRF）；
  4. `encode_chunk_final()` 从原片按精确帧窗口 + 预卷重新编码最终分块；
  5. `_post_process_chunk()` 从原片按 `ref_frame_range=(start_frame, end_frame)` 帧精确测量最终全帧 VMAF。
- `--export-training-data` 会把 `chunk_results[*].sweep_results` 写成 JSONL，供 `RDCurveModel` 拟合 VMAF/码率曲线。

### 抽象 CRF 的单调性

`vmaf_enhanced/encoding/options.py::quality_flags()` 已把各后端的质量方向统一为"内部 CRF 越大，质量越低"：

| 后端 | FFmpeg 参数 | 方向 |
|---|---|---|
| 软件编码 | `-crf N` | 内部 CRF↑ ⇒ 质量↓ |
| NVENC | `-cq N` | 内部 CRF↑ ⇒ 质量↓ |
| QSV | `-global_quality N` | 内部 CRF↑ ⇒ 质量↓ |
| AMF | `-rc cqp -qp_i/-qp_p/-qp_b N` | 内部 CRF↑ ⇒ 质量↓ |
| VideoToolbox | `-q:v clamp(int((51-crf)*100/51),1,100)` | 内部 CRF↑ ⇒ `q:v`↓ ⇒ 质量↓ |

所以在抽象 CRF 轴上，`VMAF(crf)` 一般单调非增，`VMAF(crf) >= vmaf_target` 在低 CRF 一侧为真、高 CRF 一侧为假。二分查找只需在抽象 CRF 候选集上找最大的满足条件的候选点，不需要针对 VideoToolbox 的 `q:v` 或 NVENC 的 `cq` 单独反转方向。

风险：硬件编码器码控/整数 `-q:v` 映射和 VMAF 测量噪声可能导致局部非严格单调。方案通过"保留所有实测点、失败回退全量、最终帧精确重编码并全帧复测"兜底，并在文档中说明二分是近似搜索。

### `chunk_*_ref.mp4` 的用途

- 仅用于逐 chunk 搜索 CRF：既是 sweep/二分候选编码的输入，也是搜索阶段 VMAF 的参考片段。
- 最终编码、最终全帧 VMAF、训练特征提取均不使用它，且在 `_process_chunk()` 结束后删除。
- 由于 stream-copy 会从 chunk 起点之前的关键帧开始，片段开头可能包含前一镜头的预卷帧，结尾也可能有少量超出逻辑 chunk 的帧。最终测量使用原片 `ref_frame_range`，不包含这些帧；搜索阶段若直接对整个片段抽样，会把窗口外帧混入样本。
- **本期决策**：保留 `chunk_*_ref.mp4`，但记录逻辑窗口偏移并在搜索阶段 VMAF 采样/测量时裁剪到逻辑窗口（见下文）。彻底移除 `chunk_*_ref.mp4`、改为每轮直接从原片精确 seek 编码的方案列为后续可选优化（会增加每轮精确 seek 解码成本）。

---

## 关键设计决策

### 1. CLI 模式命名：`--crf-search {binary,full}`

为避免歧义：

- **`--crf-search {binary,full}`**，默认 `binary`：
  - `binary`：多轮二分查找（每轮通过多路编码并行探测候选点）；
  - `full`：原有的一次性全量 CRF 扫描。
- 使用 `full` 而不是 `sweep` 作为模式名，避免 `sweep` 同时承担"内部一轮批量探测"和"全量模式"两个含义。
- **内部字段和函数保留 `sweep_results` / `run_sweep`**：
  - 兼容现有代码、CSV 和训练数据导出；
  - 在注释中说明：`sweep_results` 表示"该 chunk 所有探测点的编码测量结果"，二分模式下是各轮探测点的合集，不一定是全部候选值。
- 日志中明确区分：
  - 完整模式：`Full sweep: 7 candidates ...`
  - 二分模式：`Binary probe round 1: CRF 16, 20 ...`（每轮打印实际探测的 CRF；若需要也可打印预估轮次上限）

### 2. 候选空间

- `--crf-range LO HI`，默认 `12 45`；
- 候选解析优先级：
  1. 用户提供 `--crfs` → 二分/全量只在该去重排序后的列表中搜索；
  2. 否则 → 使用 `--crf-range` 的整数闭区间，默认 `12..45`；
- 校验：`lo <= hi >= 0`，候选数至少 1；`--vmaf-sample-stride >= 1`。

### 3. 每轮探测数量

- 每轮最多 2 个候选点（`SEARCH_WIDTH = 2`），通过一次多路编码并行完成，复用现有共享解码的 multi-lane 管线。
- 候选数量 N 时总探测数为 O(log N) 级；每轮 2 点可将串行轮次减半，代价是总探测数可能比经典单点二分多 0–1 个。
- 某轮若剩余区间不超过 2 个候选，可一次探测完并结束。

### 4. 搜索阶段 VMAF 抽样

- CLI：`--vmaf-sample-stride K`（默认 `1`，即关闭；K>=1）。
- 生效范围：**只用于 Dynamic Optimizer 逐 chunk CRF 搜索的 VMAF 测量**（二分 probe 与 full CRF sweep）。
- 最终成片测量（`_post_process_chunk()`）强制 `stride=1` 全帧测量。
- 步长自适应：每 chunk 实际使用 `effective_stride = max(1, min(K, frame_count // MIN_SAMPLE_FRAMES))`，`MIN_SAMPLE_FRAMES` 默认 12（常量，先不暴露 CLI）；短 chunk 自动减小步长，保证最低采样帧数。
- 同一 chunk 内所有候选 CRF 使用完全相同的有效步长和相位，保证相对比较一致。

### 5. 逻辑窗口裁剪（开头/结尾混入关键帧）

- 搜索阶段 VMAF 只统计逻辑窗口 `[chunk.start_frame, chunk.end_frame)` 内的帧：
  - 计算 `clip_start_frame`：源关键帧中 `<= chunk.start_frame` 的最近一个关键帧（与 `split_chunk()` 的 `-ss` stream-copy 行为对应）；
  - `offset = max(0, chunk.start_frame - clip_start_frame)`；
  - 逻辑帧数 `logical_frames = chunk.frame_count`；
  - 参考分支和失真分支应用完全相同的窗口裁剪 + 采样规则，等价于：
    - 仅保留 `offset <= n < offset + logical_frames` 的帧；
    - 且 `(n - offset) % effective_stride == 0`。
- 采样相位以逻辑 chunk 起点为基准，避免预卷长度打乱采样相位。
- 校验 clip 帧数是否至少覆盖 `offset + logical_frames`：
  - 若 clip 过短或偏移无法可靠确认：该 chunk 回退为 `stride=1` 且按现有全片段测量，记录 warning；
  - 不盲目使用错误偏移。
- 最终全帧测量继续使用原片 `ref_frame_range`，不涉及该 offset。

### 6. 探测失败时回退现有逻辑

- 某轮探测编码或测量失败（结果缺失 / VMAF 为 `None`）：不再信任二分区间，改为"补齐全量 sweep 并复用已测点"，记录失败候选；
- 对剩余尚未测过的候选执行现有全量 sweep（可一次多路或分批）；
- 合并"已成功探测点 + 补齐 sweep 点"，继续交给 `select_optimal()`；
- 已测过的点不重复编码，直接复用缓存的 `QualityResult`；
- 若失败来自某个特定 CRF 导致整批多路编码失败：把该 CRF 单独隔离重试或跳过并记录 warning，避免再次拖垮整批补齐 sweep；
- 若补齐后仍无任何有效结果，才走原"全量 sweep 全部失败"的兜底逻辑；
- 这样既避免二分因单点异常丢掉正确结果，又不浪费已完成的探测编码。

实现细节：

- 搜索过程维护 `evaluated: dict[int, QualityResult]` 缓存，键为 CRF；
- 探测回调每轮返回候选 → 结果列表；若期望候选缺失或结果 `vmaf is None`，标记失败候选并触发补齐；
- 补齐阶段：
  1. 计算 `missing = [c for c in candidates if c not in evaluated]`；
  2. 尝试批量（利用现有 multi-lane，可按轮次宽度 2 或更大批量）运行 `run_sweep`；
  3. 若某批整体失败，改为对 `missing` 中每个 CRF 单 lane 独立重试；仍失败则记录 warning 并跳过该 CRF；
  4. 成功点写入缓存；最终合并 `evaluated.values()`，按码率升序交给 `select_optimal()`；
  5. 若缓存为空，走现有"全量 sweep 全部失败"兜底（`select_optimal` 返回 `None`，最终编码使用原有默认参数逻辑）。
- 补齐阶段的 VMAF 测量沿用同一 chunk 的抽样步长与逻辑窗口配置，保持数据口径一致。

### 7. 训练数据导出的影响与保护

影响：

- `training_data.py` 要求每个 chunk 至少 2 个有效 `(crf, vmaf, bitrate)` 点；二分只探测边界附近的少数点，点数少且覆盖窄，二次 VMAF 曲线与 log(rate) 线性曲线拟合不稳定，外推差；极端情况下记录被跳过；
- 抽样 VMAF 会让 `sweep` 中的 VMAF 变成抽样估计值，而 `optimal_vmaf` 来自全帧复测，存在尺度/噪声不一致，训练出的 `RDCurveModel` 预测会偏移；
- 二分选出的 `optimal_crf` 标签可能偏向边界附近的局部最优，与全扫数据分布不同。

保护策略：

- `--export-training-data` 与搜索优化组合时，强制：
  - 使用全量 CRF 扫描（`crf_search` 实际生效为 `full`）；
  - 搜索阶段 VMAF 抽样步长强制为 `1`（全帧）；
  - 在日志中明确提示：`Training data export requires full CRF sweep and full-frame VMAF; overriding binary/sampling for this run`。
- 文档和示例中的训练数据命令显式写 `--crf-search full`，不启用 `--vmaf-sample-stride`。
- Manifest 记录生效的 `crf_search`、`crf_range`、`vmaf_sample_stride`，避免运行记录与实际模式不一致。
- 可选：JSONL 记录增加 `crf_search`、`vmaf_sample_stride` 元数据字段（不影响 `RDCurveModel.fit()` 忽略额外字段）；不推荐用二分/抽样数据训练模型。

### 8. 硬件并行利用

- **CPU VMAF 路径**（含 VideoToolbox + CPU libvmaf）：`encode_multilane_with_vmaf()` 编码完即释放硬件编码门控，再由全局 lane 池以独立 FFmpeg 进程并行测量；抽样使每个测量耗时约按 1/K 下降，减少 CPU 尾延迟，让硬件编码器更连续地工作。
- **CUDA in-loop 路径**（NVENC + libvmaf_cuda）：单个 FFmpeg 进程同时占用 `hw_sessions=lanes` 和 `--vmaf-cuda-jobs` 进程门控直到编码+测量全部结束；抽样缩短测量阶段，使 NVENC session 更早释放。
- **VideoToolbox 媒体引擎**：并发硬件编码争用明显，默认 `--hw-encoder-jobs 1` 保持不变；通过抽样 + `--jobs 2~3` 让 CPU VMAF 与下一 chunk 编码重叠即可，不建议默认提高硬件并发。
- **NVENC 并发配合**：二分每轮 2 个 lane，可根据 session 上限调整 `--jobs` 与 `--vmaf-cuda-jobs`（例如 `--jobs 4 --vmaf-cuda-jobs 4` 对应约 8 个 NVENC session，需在目标显卡上实测 VRAM/吞吐）；保持 `--hw-encoder-sessions` 门控语义不变。
- 抽样只降低 VMAF 侧瓶颈，不改变编码总工作量与硬件编码吞吐上限；多进程并发还需考虑硬件解码器会话与 CPU 解码压力。

---

## 分文件改动清单

### 1. `vmaf_enhanced/models.py`

- `DynamicOptimizerConfig` 新增字段：
  - `crf_search: str = "binary"`（`binary` / `full`）
  - `crf_range: tuple = (12, 45)`
  - `vmaf_sample_stride: int = 1`
- `ChunkInfo`（或搜索本地状态）记录：
  - `sweep_ref_start_frame: int = 0`（stream-copy 片段起始源帧，用于计算逻辑窗口 offset；可在 `build_chunks()` 中基于已有 `kf_frames` 计算）。

### 2. 新增 `vmaf_enhanced/optimizer/crf_search.py`

- 常量：`DEFAULT_CRF_RANGE = (12, 45)`、`DEFAULT_SEARCH_WIDTH = 2`、`MIN_SAMPLE_FRAMES = 12`。
- `resolve_crf_candidates(crfs, crf_range) -> list[int]`：按优先级返回候选列表，校验非空和范围合法。
- `effective_sample_stride(frame_count, requested_stride, min_frames=MIN_SAMPLE_FRAMES) -> int`。
- `binary_search_crf(...)`：
  - 维护修复：输入候选列表按升序排列；每轮选取最多 `width` 个内部候选点，一次回调批量探测；根据最后满足与第一个失败候选缩小闭区间；
  - 维护 `evaluated` 缓存；结果完整且 VMAF 有效时继续；
  - 返回所有有效测量结果及失败候选信息，供上层决定是否进入补齐流程。
- 补齐逻辑（可在本模块或 `dynamic.py` 封装）：
  - `run_full_sweep_fallback(...)`：对未测候选执行全量/分批扫描；整批失败时单 CRF 隔离重试；复用已测缓存，合并结果；
  - 若某 CRF 重试仍失败，记录 warning 并跳过；
  - 返回合并后的有效结果列表与失败候选列表。
- 算法纯逻辑与编码解耦，通过回调注入 `probe(candidates) -> list[QualityResult]`，便于单测。

### 3. `vmaf_enhanced/optimizer/pipeline.py`

- 从 `run_pipeline()` 抽取 `run_sweep(cfg, sweep, *, sample_stride=1, logical_offset_frames=0, logical_frame_count=None)`：
  - 保留 `run_pipeline()` 的一次性初始化与默认行为；
  - `run_sweep()` 负责多路编码、指标解析、`QualityResult` 构造与日志；
  - 将采样与逻辑窗口参数透传给 `encode_multilane_with_vmaf()`。
- 行为兼容：`run_pipeline()` 原有调用方无需改动。

### 4. `vmaf_enhanced/optimizer/dynamic.py`

- `_process_chunk()`：
  - 保留 `split_chunk()` 生成 `chunk_*_ref.mp4`（仅搜索使用）；
  - 计算 `offset = max(0, chunk.start_frame - chunk.sweep_ref_start_frame)`；校验片段帧数，异常时回退 `stride=1` 且不裁剪并 warning；
  - 计算 `effective_stride`；
  - 分支：
    - `do_cfg.crf_search == "binary"` 且 `optimize_mode == "crf"` 且启用 VMAF 且不导出训练数据：
      - 候选集 = `resolve_crf_candidates(cfg.crfs, do_cfg.crf_range)`；
      - 探测回调调用 `run_sweep(chunk_cfg, [("crf", v) ...], sample_stride=..., logical_offset_frames=..., logical_frame_count=...)`；
      - 执行二分；异常/缺失触发补齐逻辑；
      - 合并结果按码率升序作为 `sweep_results`，调用现有 `select_optimal()`；
      - 日志：每轮 probe CRF 与 VMAF/码率、最终选择、失败候选与回退提示。
    - 其他情况（`full`、bitrate 模式、禁用 VMAF、导出训练数据保护）：
      - 保留现有全量路径；CRF 模式时同样应用逻辑窗口与采样步长（导出训练数据时强制 `stride=1`）；
      - 完整模式日志：`Full sweep: N candidates ...`。
  - 最终编码 `encode_chunk_final()` 与后处理 `_post_process_chunk()` 不改语义；最终全帧测量强制 `stride=1`。
  - `export_training_data` 与默认二进制/抽样组合时强制 `full` + `stride=1` 并打印明显提示。

### 5. `vmaf_enhanced/encoding/multilane.py`

- `encode_multilane_with_vmaf()` 新增关键字参数：
  - `sample_stride: int = 1`
  - `logical_offset_frames: int = 0`
  - `logical_frame_count: Optional[int] = None`
- **CPU VMAF 路径**：将上述参数传给 `run_ffmpeg_metrics()`，对参考与失真分支应用相同窗口裁剪/采样。
- **in-loop CUDA 路径**：在 `[ref_i]` 与 `[dec:i]` 两条分支进入 `format/hwupload_cuda/libvmaf_cuda` 之前插入相同的窗口裁剪/采样滤镜；只上传和计算抽样帧。实现后需在 FFmpeg 7.1+ 上实测验证 loopback + select 帧同步行为；若失败沿用现有 CPU 回退路径。
- 可选：抽取共享辅助函数生成窗口+采样滤镜片段，避免 CPU/in-loop 表达式不一致。

### 6. `vmaf_enhanced/metrics/runner.py`（及 `metrics/filters.py`）

- `run_ffmpeg_metrics()` 新增可选参数 `sample_stride`、`logical_offset_frames`、`logical_frame_count`（默认不启用，向后兼容）。
- 在 `_build_fc()` 的 `[dist]` 与 `[ref]` 分支、HDR normalise / format / CUDA 上传 / PSNR/SSIM 之前，应用相同帧窗口与采样滤镜：
  - 逻辑窗口条件 + `(n - offset) % stride == 0`；
  - 保证两条分支帧时间戳/输出顺序对齐，framesync 正确配对；
  - 采样后 PSNR/SSIM 若共享同一分支也仅测抽样帧；最终全帧测量不受影响。
- `parse_vmaf_log()` 保持按现有字段解析；抽样模式返回的逐帧列表为抽样帧序列，仅用于搜索，不用于最终报告。

### 7. `vmaf_enhanced/cli/pipeline.py`

- Dynamic Optimizer 参数组新增：
  - `--crf-search {binary,full}`，默认 `binary`，帮助说明模式差异与训练导出限制；
  - `--crf-range LO HI`，`nargs=2, type=int`，默认 `[12, 45]`；
  - `--vmaf-sample-stride K`，默认 `1`，说明只作用于逐 chunk 搜索阶段。
- 校验：
  - `lo < hi`（或 `lo <= hi` 且非负）、`K >= 1`；
  - 非 CRF 模式或禁用 VMAF 时 binary 不适用，回退 full 并 warning（不破坏默认 `binary` 下 `--optimize-mode bitrate` / `--no-vmaf` 的调用）；
  - 导入 `_build_do_cfg()` 传入新字段；
  - 启动日志打印 `CRF search`、候选范围、采样 stride。
- `--export-training-data` 生效时按第 7 节执行强制覆盖并提示。

### 8. `vmaf_enhanced/reporting/manifest.py`

- `dynamic_optimizer`（或 `encode_config`）记录：
  - `crf_search`（实际生效值）
  - `crf_range`
  - `vmaf_sample_stride`（实际生效值）
  - 可选：每 chunk 探测点数、失败候选列表。

### 9. 文档更新

- `docs/README_CH.md`、`README.md`：
  - 配置表新增 `--crf-search`、`--crf-range`、`--vmaf-sample-stride`；
  - 说明默认 binary、`full` 用于完整 RD 曲线/训练数据、抽样只用于搜索并最终全帧复测；
  - 增加硬件并发建议（VideoToolbox vs NVENC）与训练数据导出保护提示。
- `docs/用法.md`：
  - 日常场景一可直接使用默认二分；说明 `--crf-range`/`--crfs` 优先级；
  - 场景二 Oracle 导出训练数据命令补 `--crf-search full`，且不加 VMAF 抽样；
  - 增加硬件并行调优示例与注意事项。
- `docs/并行与硬件加速.md`：
  - 补充 chunk 逻辑窗口裁剪、抽样滤镜、探测失败回退、并发门控配合说明。

---

## 测试计划

### 新增 `tests/test_crf_search.py`

- 伪 `probe` 模拟单调 `VMAF(CRF)` 曲线：
  - 命中目标边界；
  - 全部达标 → 选最大 CRF / 最低码率；
  - 全部不达标 → 选最高 VMAF；
  - 单候选、`--crfs` 优先于 `--crf-range`、默认区间 `12..45`；
  - 探测次数与轮次为对数级；不重复探测同一候选；
  - 局部非单调噪声曲线仍能终止并返回实测结果；
  - **探测失败回退**：
    - 某轮结果缺失或 VMAF 为 None → 触发补齐剩余候选；
    - 已测点直接复用，不重复调用 probe；
    - 整批编码失败 → 单 CRF 隔离重试；仍失败则记录并跳过；
    - 补齐后仍无有效结果 → 返回空结果走既有兜底。
- 有效步长计算：短 chunk 自适应、最小采样帧数、stride=1 不变。

### 新增/扩展采样滤镜测试

- `tests/test_vmaf_sampling.py`（或并入 metrics/encoding 测试）：
  - stride=1 且无窗口裁剪时不插入采样/裁剪滤镜（保持现有命令完全一致）；
  - stride>1 时失真/参考两条分支包含等价窗口+采样表达式；
  - 逻辑 offset/count 正确应用且两分支一致；
  - in-loop CUDA 图在 `[ref_i]`/`[dec:i]` 上都插入相同裁剪/采样；
  - HDR normalise、CUDA 上传、PSNR/SSIM 分支位置正确。

### 更新 `tests/test_cli.py`

- parser 默认值：`crf_search == "binary"`、`crf_range == [12, 45]`、`vmaf_sample_stride == 1`；
- 显式解析 `--crf-search full --crf-range 20 40 --vmaf-sample-stride 4`；
- 非法范围/stride 校验；
- `--export-training-data` 强制 full + stride=1 的解析/行为测试；
- `--help` 测试保持通过。

### 既有测试

- 运行 `tests/test_architecture.py`，确保新模块 `optimizer/crf_search.py` 的导入符合分层约束；
- `tests/test_reporting.py` 等按需补 manifest 字段断言。

---

## 验证步骤

1. 静态与单元测试：
   - `python -m compileall -q vmaf_enhanced`
   - `python -m unittest discover -s tests`
2. 逻辑窗口/采样冒烟：
   - 构造带关键帧预卷的测试片段，验证采样帧索引全部落在逻辑窗口内、dist/ref 配对一致、开头/结尾关键帧帧不入样；
   - 用 FFmpeg CPU libvmaf 与 CUDA in-loop 分别验证 stride=1 与 stride>1 的 VMAF 均值可用；CUDA 路径失败时确认回退 CPU 路径正常。
3. 二分与回退冒烟：
   - 对比 `--crf-search full` 与 `--crf-search binary` 在短视频上的最终所选 CRF/VMAF；
   - 人为注入某 CRF 编码/测量失败，确认触发补齐 sweep、复用已测点、隔离失败候选，最终结果不丢失。
4. 训练数据保护验证：
   - `--export-training-data` 下即使传入 `--crf-search binary` / `--vmaf-sample-stride 4`，实际也按 full + stride=1 运行，日志和 manifest 与实际一致；导出的 sweep 曲线覆盖完整 CRF 候选。
5. 硬件并发实测（可选，视设备）：
   - macOS VideoToolbox：对比抽样前后 CPU 空闲与 wall time，保持 `--hw-encoder-jobs 1`，尝试 `--jobs 2~3`；
   - NVENC：在显存允许下测试 `--jobs 4 --vmaf-cuda-jobs 4`（2 lane/轮×4 chunk ≈ 8 sessions）与默认配置的吞吐/稳定性和 session 是否超限；
   - 记录实测结论到 `docs/并行与硬件加速.md` 与 `docs/用法.md`。

---

## 假设、限制与非目标

- 假设抽象 CRF 轴单调性在绝大多数情况下成立；硬件码控和 VMAF 噪声导致的局部非单调由"已测点全量合并 + 选择实测最优 + 最终全帧复测"兜底，不追求数学上严格保证。
- 抽样 VMAF 只用于搜索选档，是近似估计；最终报告 VMAF 仍为全帧复测值；若最终远低于目标，可后续扩展 warning/邻近 CRF 重编策略（本期只记录 warning，不改最终编码流程）。
- `chunk_*_ref.mp4` 本期保留用于搜索输入与参考，仅增加逻辑窗口裁剪；"原片精确 seek 直编、移除 chunk_ref"作为后续可选优化，不在本期实现。
- 不改变 learned controller、ladder、标准 pipeline 的既有默认行为；标准 pipeline 的 `run_pipeline()` 通过抽取 `run_sweep()` 保持兼容，默认 `sample_stride=1`。
- 训练数据导出强制 full + 全帧 VMAF，避免二分/抽样数据污染 RDCurveModel 训练集。
