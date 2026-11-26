#!/usr/bin/env python3
"""
GEdit-Bench 子集抽取工具

基于 kmeans 压缩后的 representative / random 目录中的 id 列表，从 GEdit-Bench
原始数据集（HuggingFace save_to_disk 产物）中筛选样本，并写出：
    <output_dir>/kmeans/GEdit-Bench
    <output_dir>/random/GEdit-Bench

id 对齐规则与 convert_gedit_results.py 共用（同一份实现）：
- metadata 使用真实 id 列（id/key/uuid/name）时，直接按数据集中的同名列过滤；
- metadata 使用 synthetic 规则时，用 build_synthetic_ids 从数据集重建
  {task_type}_{lang}_{行号}：按 task_type + 语言列分组，组内保持数据集原始顺序，
  行号从 0 开始递增。
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

from convert_gedit_results import (
    ID_COLUMN_CANDIDATES,
    LANGUAGE_COLUMNS,
    build_synthetic_ids,
    detect_id_scheme,
)

# 压缩输出目录名 -> extract 输出子集名
SUBSET_DIR_MAP = {"kmeans": "representative", "random": "random"}
# 输出数据集目录名，与 AISBench gedit 配置中的 path 末级目录保持一致
OUTPUT_DATASET_NAME = "GEdit-Bench"


def _resolve_compressed_root(input_dir: Path) -> Path:
    """
    定位压缩结果根目录。

    调用方可能传入压缩根目录（含 representative/ 与 random/），
    也可能直接传入 representative/ 或 random/ 目录。

    Args:
        input_dir: 用户传入的压缩结果路径

    Returns:
        包含 representative/ 与 random/ 的根目录
    """
    if input_dir.name.lower() in ("representative", "random"):
        return input_dir.parent
    if (input_dir / "representative").is_dir() or (input_dir / "random").is_dir():
        return input_dir
    raise FileNotFoundError(
        f"{input_dir} 不是压缩结果目录：未找到 representative/ 或 random/ 子目录"
    )


def _read_ids(subset_dir: Path) -> list:
    """
    读取某个子集（representative/random）中的 id 列表。

    优先读取该目录下的 metadata CSV 的 id 列，读不到再退回 *_ids.json。

    Args:
        subset_dir: representative 或 random 目录

    Returns:
        id 字符串列表
    """
    for csv_path in sorted(subset_dir.glob("*.csv")):
        ids = []
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "id" not in reader.fieldnames:
                continue
            for row in reader:
                if row.get("id") is not None:
                    ids.append(str(row["id"]))
        if ids:
            return ids

    for json_path in sorted(subset_dir.glob("*_ids.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and data:
            return [str(item) for item in data]

    return []


def _load_dataset(source_dir: Path):
    """读取 HF save_to_disk 数据集（datasets 仅在函数体内导入）。"""
    from datasets import DatasetDict, load_from_disk

    dataset = load_from_disk(str(source_dir))
    if isinstance(dataset, DatasetDict):
        raise ValueError(
            f"{source_dir} 是 DatasetDict，AISBench 的 GEdit 数据集只支持 Dataset，"
            f"可用字段: {list(dataset.keys())}"
        )
    return dataset


def _first_matching_column(columns, candidates):
    """在列名中按候选顺序查找（大小写不敏感），找不到返回 None。"""
    lower_map = {str(col).strip().lower(): col for col in columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def _build_dataset_ids(dataset, scheme: str) -> list:
    """
    按 metadata 使用的 id 规则，为数据集每一行生成 id。

    Args:
        dataset: HF Dataset
        scheme: "synthetic" 或 "key"（由 detect_id_scheme 推断）

    Returns:
        与数据集等长的 id 列表
    """
    columns = list(dataset.column_names)

    if scheme == "synthetic":
        task_column = _first_matching_column(columns, ["task_type"])
        lang_column = _first_matching_column(columns, LANGUAGE_COLUMNS)
        if task_column is None or lang_column is None:
            raise ValueError(
                "metadata 使用 synthetic id 规则，但数据集中缺少 task_type 或语言列，"
                f"无法重建 id；实际字段: {columns}"
            )
        # 与 convert 侧共用 build_synthetic_ids：按 (task_type, lang) 分组、组内保持原始顺序
        subset_keys = list(zip(dataset[task_column], dataset[lang_column]))
        return build_synthetic_ids(subset_keys)

    key_column = _first_matching_column(columns, ID_COLUMN_CANDIDATES)
    if key_column is None:
        raise ValueError(
            f"metadata 使用真实 id 列，但数据集中缺少 {ID_COLUMN_CANDIDATES} 之一；"
            f"实际字段: {columns}"
        )
    return [str(value) for value in dataset[key_column]]


def _detect_source_dir():
    """
    自动探测 GEdit-Bench 数据集目录（HF save_to_disk 产物）。

    Returns:
        探测到的目录 Path，全部不存在时返回 None
    """
    tool_dir = Path(__file__).resolve().parent
    mini_root = tool_dir.parents[1]
    candidates = [
        mini_root.parent / "GEdit-Bench",
        mini_root.parent.parent / "GEdit-Bench",
        mini_root / "GEdit-Bench",
        tool_dir / "GEdit-Bench",
        Path.cwd() / "ais_bench" / "datasets" / "GEdit-Bench",
        Path.cwd() / "datasets" / "GEdit-Bench",
        Path.cwd() / "GEdit-Bench",
        Path("../../ais_bench/datasets/GEdit-Bench"),
        Path("../GEdit-Bench"),
        Path("D:/code/aisbench/datasets/GEdit-Bench"),
    ]
    for candidate in candidates:
        if (candidate / "state.json").exists() or (candidate / "dataset_info.json").exists():
            return candidate
    return None


def _save_subset(dataset, save_dir: Path) -> None:
    """把筛选后的数据集保存到 save_dir（已存在时先删除）。"""
    if save_dir.exists():
        shutil.rmtree(save_dir)
    save_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(save_dir))


def extract_subsets(input_dir: str, output_dir: str, source_dir: str = None) -> None:
    """
    按压缩后的 id 集合从 GEdit-Bench 原始数据集中抽取 kmeans / random 子集。

    Args:
        input_dir: 压缩结果路径（压缩根目录，或其中的 representative/random 目录）
        output_dir: 输出目录，生成 <output_dir>/kmeans/GEdit-Bench 与 random/GEdit-Bench
        source_dir: GEdit-Bench 原始数据集目录（HF save_to_disk），不传则自动探测
    """
    compressed_root = _resolve_compressed_root(Path(input_dir))

    if source_dir is None:
        detected = _detect_source_dir()
        if detected is None:
            raise FileNotFoundError(
                "未找到 GEdit-Bench 数据集目录（HF save_to_disk 产物），"
                "请通过 --source-dir 指定，例如 --source-dir D:/code/aisbench/datasets/GEdit-Bench"
            )
        source_path = detected
    else:
        source_path = Path(source_dir)
        if not source_path.is_dir():
            raise FileNotFoundError(f"GEdit-Bench 数据集目录不存在: {source_path}")

    print(f"压缩结果根目录: {compressed_root}")
    print(f"原始数据集目录: {source_path}")

    dataset = _load_dataset(source_path)
    print(f"数据集字段: {list(dataset.column_names)}, 样本数: {len(dataset)}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for subset_name, dir_name in SUBSET_DIR_MAP.items():
        subset_input = compressed_root / dir_name
        if not subset_input.is_dir():
            print(f"警告: 找不到 {dir_name} 目录: {subset_input}，跳过 {subset_name} 子集")
            continue

        selected_ids = _read_ids(subset_input)
        if not selected_ids:
            print(f"警告: 未能从 {subset_input} 读取到 id，跳过 {subset_name} 子集")
            continue

        # id 规则由 id 形态自动推断，与 convert 侧共用 detect_id_scheme / build_synthetic_ids
        scheme = detect_id_scheme(selected_ids)
        row_ids = _build_dataset_ids(dataset, scheme)
        selected_set = set(selected_ids)

        # 保持数据集原始顺序，保证结果可复现
        indices = [i for i, row_id in enumerate(row_ids) if row_id in selected_set]
        missing = selected_set - set(row_ids)
        if missing:
            print(f"  警告: {len(missing)} 个 id 在数据集中找不到，例如: {sorted(missing)[:5]}")

        subset_dataset = dataset.select(indices)
        save_dir = output_path / subset_name / OUTPUT_DATASET_NAME
        _save_subset(subset_dataset, save_dir)

        print(
            f"{subset_name}: id 规则={scheme}，选中 {len(subset_dataset)}/{len(dataset)} 条，"
            f"已保存到 {save_dir}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract GEdit-Bench subsets from compressed metadata")
    parser.add_argument("input_dir", help="压缩结果路径（压缩根目录或 representative/random 目录）")
    parser.add_argument("output_dir", help="输出目录")
    parser.add_argument("--source-dir", "-s", default=None, help="GEdit-Bench 原始数据集目录，不传则自动探测")
    args = parser.parse_args()

    extract_subsets(args.input_dir, args.output_dir, args.source_dir)
    print(f"Subsets extracted successfully to {args.output_dir}")
