"""Training-data export, merge, and loading for the learned controller."""

import json
import logging
import math
import os

from .auto_quality import compute_frame_stats

log = logging.getLogger(__name__)

TASK_FIELD = "task"

# 从 run_manifest.json 保留到训练数据任务对象中的配置字段
TASK_CONFIG_KEYS = (
    "pipeline_version",
    "git_hash",
    "source",
    "source_keyframes",
    "hdr_vmaf",
    "encode_config",
    "dynamic_optimizer",
    "tool_versions",
)


def task_config_from_manifest(manifest: dict) -> dict:
    """Extract the reusable encoding/source config from a run_manifest dict."""
    return {key: manifest[key] for key in TASK_CONFIG_KEYS if manifest.get(key) is not None}


def _features(rec: dict) -> dict:
    return rec.get("features") or {}


def _geom_key(rec: dict) -> tuple:
    f = _features(rec)
    return (
        f.get("chunk_index"),
        f.get("start_time"),
        f.get("end_time"),
        f.get("frame_count"),
    )


def _feature_sig(rec: dict) -> tuple:
    f = _features(rec)
    return (
        f.get("duration"),
        f.get("si"),
        f.get("ti"),
        f.get("mean_luma"),
        f.get("luma_range"),
    )


def _feature_sig_equal(a: dict, b: dict) -> bool:
    for x, y in zip(_feature_sig(a), _feature_sig(b)):
        if x is None or y is None:
            if x is not y:
                return False
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not math.isclose(float(x), float(y), rel_tol=0.0, abs_tol=1e-3):
                return False
        elif x != y:
            return False
    return True


def build_training_record(chunk_result, task: str = "",
                          min_sweep_points: int = 2) -> dict:
    """Build one JSON record for a chunk; returns None if fewer than
    min_sweep_points valid sweep points (2 for a standalone record).

    Record structure:
      task                 — task name (output directory name); lets
                             "添加训练数据" merge supplemental CRF sweeps into
                             the original task's records and reuse its manifest
      features             — content-complexity features from extract_shot_features()
      sweep                — list of {crf, bitrate_kbps, vmaf} RD-curve sample points
      optimal_crf          — CRF the oracle selected (int or null)
      optimal_vmaf         — measured VMAF of the final encode (float or null)
      optimal_bitrate_kbps — measured bitrate of the final encode
    """
    if not chunk_result.features:
        return None

    sweep_curve = []
    for r in chunk_result.sweep_results:
        if r.crf is not None and r.vmaf is not None:
            point = {
                "crf":          r.crf,
                "bitrate_kbps": round(r.bitrate_kbps, 2),
                "vmaf":         round(r.vmaf, 4),
            }
            p1 = getattr(r, "vmaf_p1", None)
            p5 = getattr(r, "vmaf_p5", None)
            mn = getattr(r, "vmaf_min", None)
            frames = getattr(r, "vmaf_frames", None) or []
            if frames and (p1 is None or p5 is None or mn is None):
                stats = compute_frame_stats(frames)
                p1 = p1 if p1 is not None else stats["vmaf_p1"]
                p5 = p5 if p5 is not None else stats["vmaf_p5"]
                mn = mn if mn is not None else stats["vmaf_min"]
            if p1 is not None:
                point["vmaf_p1"] = round(float(p1), 4)
            if p5 is not None:
                point["vmaf_p5"] = round(float(p5), 4)
            if mn is not None:
                point["vmaf_min"] = round(float(mn), 4)
            sweep_curve.append(point)
    if len(sweep_curve) < max(1, int(min_sweep_points)):
        return None   # need ≥2 RD points for a standalone record

    return {
        TASK_FIELD:             task,
        "features":             chunk_result.features,
        "sweep":                sorted(sweep_curve, key=lambda x: x["crf"]),
        "optimal_crf":          chunk_result.optimal.crf if chunk_result.optimal else None,
        "optimal_vmaf":         (
            round(chunk_result.vmaf, 4) if chunk_result.vmaf is not None else None
        ),
        "optimal_bitrate_kbps": round(chunk_result.bitrate_kbps, 2),
    }


def merge_training_records(existing: dict, incoming: dict) -> dict:
    """Merge sweep points of two records for the same task + chunk.

    Sweep points are keyed by CRF (incoming overrides existing at the same CRF).
    The original optimal_* triple is preserved unless the incoming record
    carries a non-null optimal_crf (e.g. a supplemental sweep-only record must
    not wipe the oracle's optimal selection).
    """
    points = {p["crf"]: p for p in existing.get("sweep", []) if "crf" in p}
    for p in incoming.get("sweep", []):
        if "crf" in p:
            points[p["crf"]] = p

    merged = dict(existing)
    if incoming.get(TASK_FIELD):
        merged[TASK_FIELD] = incoming[TASK_FIELD]
    merged["sweep"] = sorted(points.values(), key=lambda p: p["crf"])

    if incoming.get("optimal_crf") is not None:
        for key in ("optimal_crf", "optimal_vmaf", "optimal_bitrate_kbps"):
            merged[key] = incoming.get(key)
    else:
        for key in ("optimal_crf", "optimal_vmaf", "optimal_bitrate_kbps"):
            if key not in merged:
                merged[key] = incoming.get(key)
    return merged


def _find_match(records: list[dict], incoming: dict) -> int:
    task = incoming.get(TASK_FIELD, "")
    geom = _geom_key(incoming)
    for i, rec in enumerate(records):
        if _geom_key(rec) != geom:
            continue
        rec_task = rec.get(TASK_FIELD, "")
        if rec_task == task:
            return i
        # 兼容旧版无 task 字段的数据：按任务名 + 分块特征指纹匹配并回填 task
        if not rec_task and _feature_sig_equal(rec, incoming):
            return i
    return -1


def _chunk_sort_key(rec: dict) -> tuple:
    f = _features(rec)
    idx = f.get("chunk_index")
    if isinstance(idx, (int, float)):
        return (0, idx, 0.0)
    start = f.get("start_time")
    return (1, 0, float(start) if isinstance(start, (int, float)) else 0.0)


def save_training_records(records: list[dict], path: str,
                          task_configs: dict | None = None) -> None:
    """Write flat records grouped by task — one task object per JSONL line.

    Each line:
      {"task": "<task_name>", "config": {...}, "chunks": [chunk_entry, ...]}
    where config is the encoding/source configuration copied from the task's
    run_manifest.json (omitted if unknown) and a chunk_entry is {features,
    sweep, optimal_crf, optimal_vmaf, optimal_bitrate_kbps}.
    """
    task_configs = task_configs or {}
    grouped: dict[str, list[dict]] = {}
    for rec in records:
        task = rec.get(TASK_FIELD, "") or ""
        entry = {k: v for k, v in rec.items() if k != TASK_FIELD}
        grouped.setdefault(task, []).append(entry)
    for chunks in grouped.values():
        chunks.sort(key=_chunk_sort_key)

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for task, chunks in grouped.items():
            line = {TASK_FIELD: task}
            if task_configs.get(task):
                line["config"] = task_configs[task]
            line["chunks"] = chunks
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_task_configs(path: str) -> dict[str, dict]:
    """Read task-level config blocks from a grouped training-data JSONL file."""
    configs: dict[str, dict] = {}
    if not os.path.exists(path):
        return configs
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "chunks" in obj:
                cfg = obj.get("config")
                if isinstance(cfg, dict):
                    configs[obj.get(TASK_FIELD, "") or ""] = cfg
    return configs


def load_task_config(path: str, task: str) -> dict | None:
    """Look up one task's stored config block in the training-data file."""
    return load_task_configs(path).get(task)


def load_task_entry(path: str, task: str) -> dict | None:
    """Return the full task object {task, config?, chunks} for one task.

    Supports the grouped format directly; legacy flat files with a matching
    task field are assembled into a task object (without config).
    """
    if not os.path.exists(path):
        return None
    flat_chunks: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if "chunks" in obj:
                if (obj.get(TASK_FIELD) or "") == task:
                    entry = dict(obj)
                    entry["chunks"] = [dict(c) for c in (obj.get("chunks") or [])
                                       if isinstance(c, dict)]
                    return entry
            elif (obj.get(TASK_FIELD) or "") == task:
                flat_chunks.append({k: v for k, v in obj.items() if k != TASK_FIELD})
    if flat_chunks:
        return {TASK_FIELD: task, "chunks": flat_chunks}
    return None


def load_training_records(path: str, consolidate: bool = True) -> list[dict]:
    """Read JSONL training data (new grouped format + legacy flat format).

    New format: one task per JSONL line —
      {"task": "...", "chunks": [chunk_entry, ...]}
    Legacy format: one chunk per line with an optional "task" field.
    Returns a flat list of chunk records, each carrying the task field.

    When consolidate=True, records for the same task + chunk are merged into one
    with the union of their sweep points (defensive against duplicate entries).
    """
    records: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            if "chunks" in obj:
                task = obj.get(TASK_FIELD, "") or ""
                chunks = obj.get("chunks") or []
                if not isinstance(chunks, list):
                    raise ValueError(f"{path}:{line_no}: 'chunks' must be a list")
                for chunk in chunks:
                    if not isinstance(chunk, dict):
                        raise ValueError(
                            f"{path}:{line_no}: chunk entry must be a JSON object"
                        )
                    rec = dict(chunk)
                    rec[TASK_FIELD] = task
                    records.append(rec)
            else:
                records.append(obj)   # legacy flat chunk record
    if consolidate:
        records = consolidate_training_records(records)
    return records


def consolidate_training_records(records: list[dict]) -> list[dict]:
    """Merge records sharing the same task + chunk geometry."""
    merged: list[dict] = []
    index: dict = {}
    for rec in records:
        geom = _geom_key(rec)
        if geom == (None, None, None, None):
            merged.append(rec)   # no chunk identity — keep as-is
            continue
        key = (rec.get(TASK_FIELD, ""), geom)
        if key in index:
            merged[index[key]] = merge_training_records(merged[index[key]], rec)
        else:
            index[key] = len(merged)
            merged.append(rec)
    if len(merged) != len(records):
        log.info(
            "Consolidated %d training records into %d (merged same-task chunks)",
            len(records), len(merged),
        )
    return merged


def export_training_data(chunk_results: list, path: str, task: str = "",
                         task_config: dict | None = None,
                         min_sweep_points: int = 2) -> None:
    """
    Add or update per-chunk training records for `task` in a JSONL file.

    Output is grouped by task: one line per task —
      {"task": "...", "config": {...}, "chunks": [chunk_entry, ...]}
    where config is copied from the run manifest (source, encode_config,
    dynamic_optimizer, hdr_vmaf, tool_versions) so later add-training-data
    runs can reuse encoding parameters directly from this file.

    Records are matched by task name + chunk geometry, so supplemental sweeps
    (e.g. new CRF points) merge into existing chunks instead of duplicating
    them. Records written by older versions (flat per-chunk lines, with or
    without a `task` field) are migrated to the grouped format on write.

    Accumulate records from multiple titles/tasks across many sessions; a
    record needs at least 2 sweep points to be exported.
    """
    incoming = []
    for cr in sorted(chunk_results, key=lambda x: x.chunk.index):
        rec = build_training_record(
            cr, task=task, min_sweep_points=min_sweep_points,
        )
        if rec is not None:
            incoming.append(rec)

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    task_configs = load_task_configs(path)
    if task and task_config:
        task_configs[task] = task_config
    existing = (
        load_training_records(path, consolidate=False) if os.path.exists(path) else []
    )

    n_added = n_merged = 0
    for rec in incoming:
        idx = _find_match(existing, rec)
        if idx >= 0:
            existing[idx] = merge_training_records(existing[idx], rec)
            n_merged += 1
        elif len(rec.get("sweep") or []) >= 2:
            # a standalone record still needs >=2 RD points to fit a curve
            existing.append(rec)
            n_added += 1

    save_training_records(existing, path, task_configs=task_configs)

    log.info(
        "Training data → %s  (%d new, %d updated, %d total records; task=%r)",
        path, n_added, n_merged, len(existing), task,
    )
