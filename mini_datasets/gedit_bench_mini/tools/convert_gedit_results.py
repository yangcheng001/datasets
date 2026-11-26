#!/usr/bin/env python3
"""
GEdit-Bench 评估结果转 metadata 工具

数据来源为 StepFun 官方公开的逐样本评测结果（HF 数据集 Shiyu95/gedit_results）：
    gedit_results/<model>/                          # 模型输出图片等
    gedit_results/<model>_score/<judge>/*.csv       # 逐样本分数

其中 model 如 step1x、step1x-edit-v1p1，judge 为 gpt4o 或 qwen25vl。
每个 CSV 对应一个 task_type × 语言(en/cn) 子集，文件名形如：
    step1x-edit-v1p1_background_change_en_vie_score.csv

本工具把这些 CSV 纵向合并成一张 gedit_bench.csv，并生成 info.json：
    <output_dir>/info.json
    <output_dir>/gedit_bench.csv     # 列：id,SC,PQ,O,difficulty
"""

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np

# 数据集名，同时作为 metadata CSV 的文件名（框架要求 info.json 的 name 与 CSV 同名）
DATASET_NAME = "gedit_bench"
# 评分列（逐样本），输出 CSV 固定按此顺序
SCORE_TARGETS = ["SC", "PQ", "O"]
# 难度映射，需与 info.json 的 difficulty_map 保持一致
DIFFICULTY_MAP = {"level0": 0, "level1": 1, "level2": 2}
# judge 优先级：优先 gpt4o，找不到再 qwen25vl
JUDGE_PREFERENCE = ["gpt4o", "qwen25vl"]
# model 优先级：优先较新的 step1x-edit-v1p1，其次 step1x
MODEL_PREFERENCE = ["step1x-edit-v1p1", "step1x-edit-v1", "step1x"]
# 逐样本 id 可能出现的列名（大小写不敏感）
ID_COLUMN_CANDIDATES = ["id", "key", "uuid", "name"]
# 数据集中的语言列候选（extract 侧重建 synthetic id 时使用）
LANGUAGE_COLUMNS = ["instruction_language", "language", "lang"]

# synthetic id 形如 {task_type}_{lang}_{组内行号}
SYNTHETIC_ID_PATTERN = re.compile(r"^(?P<task_type>.+)_(?P<lang>en|cn)_(?P<index>\d+)$")

# 语言别名归一化：数据集里是 instruction_language（en/cn），文件名里是 en/cn
LANG_ALIASES = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "cn": "cn",
    "zh": "cn",
    "zhcn": "cn",
    "chinese": "cn",
}


def normalize_lang(value) -> str:
    """
    将语言标识归一化为 en / cn。

    Args:
        value: 原始语言标识（en/zh/chinese 等）

    Returns:
        归一化后的语言标识，无法识别时返回 None
    """
    if value is None:
        return None
    key = re.sub(r"[^0-9a-z]", "", str(value).lower())
    return LANG_ALIASES.get(key)


def make_synthetic_id(task_type: str, lang: str, index: int) -> str:
    """
    生成 synthetic id：{task_type}_{lang}_{行号}。

    convert 与 extract 两侧必须共用本函数，保证 id 完全一致。

    Args:
        task_type: 子集任务类型（如 background_change）
        lang: 归一化后的语言（en/cn）
        index: 该 (task_type, lang) 子集内的行号，从 0 开始

    Returns:
        形如 background_change_en_0 的字符串
    """
    return f"{task_type}_{lang}_{index}"


def build_synthetic_ids(subset_keys) -> list:
    """
    按 (task_type, lang) 分组、组内按传入顺序编号，生成 synthetic id 列表。

    convert 侧的行顺序来自 CSV 行顺序，extract 侧的行顺序来自数据集原始顺序，
    两侧使用同一规则即可对齐。调用方需保证传入的 subset_keys 与数据行一一对应。

    Args:
        subset_keys: 可迭代的 (task_type, lang) 序列

    Returns:
        与输入等长的 id 列表
    """
    counters = {}
    ids = []
    for task_type, lang in subset_keys:
        normalized_lang = normalize_lang(lang) or str(lang).strip().lower()
        norm_task_type = str(task_type).strip()
        key = (norm_task_type, normalized_lang)
        index = counters.get(key, 0)
        counters[key] = index + 1
        ids.append(make_synthetic_id(norm_task_type, normalized_lang, index))
    return ids


def is_synthetic_id(id_str) -> bool:
    """判断单个 id 是否符合 synthetic 规则。"""
    return isinstance(id_str, str) and SYNTHETIC_ID_PATTERN.match(id_str) is not None


def detect_id_scheme(ids) -> str:
    """
    根据 id 列表推断 metadata 使用的 id 规则。

    Args:
        ids: id 字符串列表

    Returns:
        "synthetic"（全部符合 {task_type}_{lang}_{行号}）或 "key"（真实 id 列）
    """
    ids = list(ids)
    if ids and all(is_synthetic_id(i) for i in ids):
        return "synthetic"
    return "key"


# ---------------------------------------------------------------------------
# 结果目录探测
# ---------------------------------------------------------------------------

def _normalize_judge(name: str):
    """把 judge 目录名归一化为 gpt4o / qwen25vl，无法识别时返回 None。"""
    norm = re.sub(r"[^0-9a-z]", "", str(name).lower())
    if norm.startswith("gpt4o") or norm.startswith("gpt4"):
        return "gpt4o"
    if norm.startswith("qwen"):
        return "qwen25vl"
    return None


def _model_rank(model: str):
    """
    model 排序键，值越小越优先。

    已知模型按 MODEL_PREFERENCE 顺序；未知模型按版本号倒序（版本新的优先）。
    """
    low = model.lower()
    for i, preferred in enumerate(MODEL_PREFERENCE):
        if low == preferred:
            return (0, i, low)
    match = re.search(r"v(\d+)p(\d+)", low)
    if match:
        return (1, -int(match.group(1)), -int(match.group(2)), low)
    match = re.search(r"v(\d+)", low)
    if match:
        return (2, -int(match.group(1)), low)
    return (3, 0, low)


def _iter_candidate_score_dirs(root: Path):
    """
    在 root 下搜索 <model>_score/<judge> 形式的评分结果目录。

    Args:
        root: 用户传入的目录（gedit_results 根目录或其上层目录）

    Returns:
        [(model, judge, Path), ...]
    """
    root = Path(root).resolve()
    candidates = []
    for dirpath, dirnames, _ in os.walk(root):
        current = Path(dirpath)
        try:
            depth = len(current.relative_to(root).parts)
        except ValueError:
            continue
        # 只在 4 层以内搜索，避免遍历整棵下载目录
        if depth >= 4:
            dirnames[:] = []
            continue
        judge = _normalize_judge(current.name)
        parent_name = current.parent.name
        if judge and parent_name.lower().endswith("_score"):
            model = parent_name[: -len("_score")] or current.parent.name
            candidates.append((model, judge, current))
    return candidates


def _select_model_and_judge(input_dir: str):
    """
    从输入目录中挑选实际使用的 model / judge 目录。

    优先级：judge（gpt4o > qwen25vl）优先，其次 model（step1x-edit-v1p1 > step1x）。

    Args:
        input_dir: 用户传入的 gedit_results 根目录（或包含它的目录）

    Returns:
        (model, judge, judge 目录 Path)
    """
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"输入目录不存在: {root}")

    candidates = _iter_candidate_score_dirs(root)

    # 也允许用户直接传入某个 judge 目录（如 .../step1x_score/gpt4o）
    if not candidates:
        judge = _normalize_judge(root.name)
        if judge and root.is_dir():
            parent_name = root.parent.name
            model = parent_name[: -len("_score")] if parent_name.lower().endswith("_score") else parent_name
            candidates = [(model, judge, root)]

    if not candidates:
        raise FileNotFoundError(
            f"在 {root} 下未找到评分结果目录（期望 <model>_score/<judge>/*.csv，judge 为 gpt4o 或 qwen25vl）"
        )

    candidates.sort(key=lambda item: (JUDGE_PREFERENCE.index(item[1]), _model_rank(item[0])))

    print("可选评分结果目录:")
    for model, judge, path in candidates:
        print(f"  - model={model}, judge={judge}: {path}")

    model, judge, judge_dir = candidates[0]
    print(f"实际选用 model={model}, judge={judge}")
    print(f"评分结果目录: {judge_dir}")
    return model, judge, judge_dir


# ---------------------------------------------------------------------------
# CSV 解析
# ---------------------------------------------------------------------------

def _parse_subset_name(filename: str, model: str):
    """
    从 CSV 文件名解析 task_type 与语言。

    例：step1x-edit-v1p1_background_change_en_vie_score.csv
        -> ("background_change", "en")

    Args:
        filename: CSV 文件名
        model: 当前使用的模型名，用于去掉文件名前缀

    Returns:
        (task_type, lang)，语言无法识别时返回 (None, None)
    """
    stem = filename
    if stem.lower().endswith(".csv"):
        stem = stem[: -len(".csv")]
    if stem.lower().endswith("_score"):
        stem = stem[: -len("_score")]
    if stem.lower().startswith(model.lower() + "_"):
        stem = stem[len(model) + 1:]

    parts = [p for p in stem.split("_") if p]
    # 从右往左找语言标记，其右侧可能是 judge/版本类后缀（如 vie），一并忽略
    for i in range(len(parts) - 1, 0, -1):
        lang = normalize_lang(parts[i])
        if lang:
            return "_".join(parts[:i]), lang
    return None, None


def _canonical_header(name: str) -> str:
    """把表头归一化：小写、去符号、去掉 point/score 等后缀。"""
    norm = re.sub(r"[^0-9a-z]", "", str(name).lower())
    for suffix in ("points", "point", "scores", "score", "avg", "mean"):
        if norm.endswith(suffix) and len(norm) > len(suffix):
            return norm[: -len(suffix)]
    return norm


def _match_score_columns(columns):
    """
    大小写不敏感地把 SC / PQ / O 匹配到实际表头（允许 _point、score 等后缀）。

    Args:
        columns: CSV 实际表头

    Returns:
        {"SC": 实际列名, "PQ": ..., "O": ...}

    Raises:
        ValueError: 缺少必需的分数列，错误信息中列出实际表头
    """
    columns = list(columns)
    canonical = {col: _canonical_header(col) for col in columns}
    mapping = {}

    for target in SCORE_TARGETS:
        target_lower = target.lower()
        exact = [col for col in columns if str(col).strip().lower() == target_lower]
        matched = exact or [col for col, canon in canonical.items() if canon == target_lower]
        if not matched:
            raise ValueError(
                f"CSV 中找不到 {target} 分数列（支持大小写不敏感，允许 _point/score 后缀），"
                f"实际表头: {columns}"
            )
        if len(matched) > 1:
            print(f"  警告: {target} 匹配到多列 {matched}，使用第一个 {matched[0]}")
        mapping[target] = matched[0]

    return mapping


def _find_id_column(columns):
    """在 CSV 表头中查找逐样本 id 列（id/key/uuid/name，大小写不敏感）。"""
    lower_map = {str(col).strip().lower(): col for col in columns}
    for candidate in ID_COLUMN_CANDIDATES:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def _parse_float(value):
    """把单元格转成 float，无法解析时返回 None。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if math.isnan(number):
        return None
    return number


def _assign_difficulty(o_values) -> list:
    """
    按 O 分三分位映射难度等级 level0/level1/level2。

    <= 1/3 分位为 level0，<= 2/3 分位为 level1，其余为 level2。

    Args:
        o_values: O 分数序列

    Returns:
        与输入等长的难度等级列表
    """
    values = np.asarray(o_values, dtype=float)
    if values.size == 0:
        return []
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    levels = np.where(values <= q1, "level0", np.where(values <= q2, "level1", "level2"))
    return [str(level) for level in levels]


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def generate_metadata(input_dir: str, output_dir: str) -> None:
    """
    把 GEdit-Bench 官方逐样本评测结果转换为 metadata。

    Args:
        input_dir: 下载后的 gedit_results 根目录（或包含它的目录）
        output_dir: metadata 输出目录，生成 info.json 与 gedit_bench.csv
    """
    model, judge, judge_dir = _select_model_and_judge(input_dir)

    records = []
    subset_summary = []
    used_id_column = None
    invalid_score_count = 0

    csv_paths = sorted(judge_dir.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"评分结果目录中没有 CSV 文件: {judge_dir}")

    # 预扫描文件名与表头：只有所有 CSV 都带 id 列时才使用真实 id，否则整体退回 synthetic
    subset_files = []
    for csv_path in csv_paths:
        task_type, lang = _parse_subset_name(csv_path.name, model)
        if lang is None:
            print(f"  警告: 无法从文件名解析 task_type/语言，跳过: {csv_path.name}")
            continue
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
        subset_files.append((csv_path, task_type, lang, _find_id_column(header)))

    if not subset_files:
        raise ValueError(f"没有可解析的子集 CSV，请检查 {judge_dir} 下的文件命名")

    has_id_column = all(item[3] is not None for item in subset_files)
    if has_id_column:
        # 各个 CSV 的 id 列名可能不同（如 key / id），按文件分别使用
        used_id_column = ",".join(sorted({str(item[3]) for item in subset_files}))
    else:
        print("  提示: 部分 CSV 缺少 id 列，全部样本改用 synthetic id 规则")

    for csv_path, task_type, lang, file_id_column in subset_files:
        id_column = file_id_column if has_id_column else None
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            score_columns = _match_score_columns(columns)

            row_count = 0
            for i, row in enumerate(reader):
                # id：优先使用 CSV 中的真实 id 列，缺失时按同一 synthetic 规则生成
                raw_id = row.get(id_column) if id_column is not None else None
                if raw_id is not None and str(raw_id).strip():
                    row_id = str(raw_id).strip()
                else:
                    row_id = make_synthetic_id(task_type, lang, i)

                record = {"id": row_id}
                for target in SCORE_TARGETS:
                    value = _parse_float(row.get(score_columns[target]))
                    if value is None:
                        invalid_score_count += 1
                        value = 0.0
                    record[target] = value
                records.append(record)
                row_count += 1

        subset_summary.append(
            {
                "file": csv_path.name,
                "task_type": task_type,
                "lang": lang,
                "count": row_count,
            }
        )
        print(f"  读取 {csv_path.name}: task_type={task_type}, lang={lang}, 样本数={row_count}")

    if not records:
        raise ValueError(f"没有解析到任何样本，请检查 {judge_dir} 下的 CSV 文件")

    if invalid_score_count:
        print(f"  警告: 有 {invalid_score_count} 个分数单元格无法解析，已按 0 处理")

    seen_ids = set()
    duplicated = 0
    for record in records:
        if record["id"] in seen_ids:
            duplicated += 1
        seen_ids.add(record["id"])
    if duplicated:
        print(f"  警告: 合并后的 id 存在 {duplicated} 个重复值，可能导致采样结果不确定")

    difficulties = _assign_difficulty([record["O"] for record in records])
    for record, level in zip(records, difficulties):
        record["difficulty"] = level

    os.makedirs(output_dir, exist_ok=True)
    csv_output_path = os.path.join(output_dir, f"{DATASET_NAME}.csv")
    fieldnames = ["id"] + SCORE_TARGETS + ["difficulty"]
    with open(csv_output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record[key] for key in fieldnames})

    sample_count = len(records)
    avg_scores = [
        sum(record[col] for record in records) / sample_count if sample_count else 0.0
        for col in SCORE_TARGETS
    ]

    # id 规则需与 extract_gedit_subsets.py 保持一致，这里一并写入 info.json
    if used_id_column is None:
        id_scheme = "synthetic"
        id_rule = (
            "id = {task_type}_{lang}_{组内行号}；task_type 与语言取自 CSV 文件名，"
            "行号从 0 开始按 CSV 行顺序递增，extract 侧按数据集 task_type + 语言列"
            "分组、组内保持原始顺序重建相同 id"
        )
    else:
        id_scheme = "key"
        id_rule = f"id 取自 CSV 的真实列 {used_id_column}，extract 侧按数据集同名列过滤"

    info_item = {
        "name": DATASET_NAME,
        "count": sample_count,
        "avg_scores": [float(avg) for avg in avg_scores],
        "score_cols": list(SCORE_TARGETS),
        "difficulty_map": dict(DIFFICULTY_MAP),
        "dataset_name": DATASET_NAME,
        "source_model": model,
        "source_judge": judge,
        "source_score_dir": str(judge_dir),
        "id_scheme": id_scheme,
        "id_column": used_id_column,
        "id_rule": id_rule,
        "subset_count": len(subset_summary),
        "subsets": subset_summary,
    }

    info_path = os.path.join(output_dir, "info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump([info_item], f, ensure_ascii=False, indent=4)

    print()
    print(f"使用 model={model}, judge={judge}, id_scheme={id_scheme}")
    print(f"共合并 {len(subset_summary)} 个子集、{sample_count} 个样本")
    print(
        "分数均值: "
        + ", ".join(f"{col}={avg_scores[i]:.4f}" for i, col in enumerate(SCORE_TARGETS))
    )
    print(f"Metadata CSV: {csv_output_path}")
    print(f"Info JSON: {info_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert GEdit-Bench official eval results to metadata")
    parser.add_argument("input_dir", help="gedit_results 根目录（或包含它的目录）")
    parser.add_argument("output_dir", help="metadata 输出目录")
    args = parser.parse_args()

    generate_metadata(args.input_dir, args.output_dir)
    print(f"Metadata generated successfully in {args.output_dir}")
