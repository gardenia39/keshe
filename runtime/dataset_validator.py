from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from common.config import load_classes

REQUIRED_COLUMNS = ["timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz", "temp"]


def validate_dataset(
    data_dir: str | Path,
    min_samples: int = 100,
    imbalance_ratio: float = 3.0,
) -> dict[str, Any]:
    """只读检查目录下原始 CSV 与同名元数据 JSON，绝不修改原始文件。"""
    root = Path(data_dir)
    valid_labels = set(load_classes().labels)
    report: dict[str, Any] = {
        "data_dir": str(root),
        "file_count": 0,
        "total_rows": 0,
        "label_counts": Counter(),
        "subject_counts": Counter(),
        "files": [],
        "warnings": [],
        "ok": True,
    }
    if not root.is_dir():
        report["ok"] = False
        report["warnings"].append(f"目录不存在: {root}")
        return report

    label_counts: Counter[str] = Counter()
    subject_counts: Counter[str] = Counter()

    for csv_path in sorted(root.rglob("*.csv")):
        item: dict[str, Any] = {"csv": str(csv_path), "rows": 0, "errors": [], "warnings": []}
        report["file_count"] += 1
        meta: dict[str, Any] = {}
        meta_path = csv_path.with_suffix(".json")
        if not meta_path.is_file():
            item["warnings"].append("缺少同名元数据 JSON（受试者/标签/批次无法核对）")
        else:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                item["errors"].append(f"元数据 JSON 读取失败: {exc}")

        label = meta.get("gesture_label")
        subject = meta.get("subject_id")
        if label is not None:
            label_str = str(label)
            label_counts[label_str] += 1
            if label_str not in valid_labels:
                item["errors"].append(f"非法手势标签 gesture_label={label_str!r}（不在 classes.json 中）")
        else:
            item["warnings"].append("元数据缺少 gesture_label")
        if subject is not None:
            subject_counts[str(subject)] += 1
        else:
            item["warnings"].append("元数据缺少 subject_id")

        try:
            with csv_path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                missing = [c for c in REQUIRED_COLUMNS if c not in headers]
                if missing:
                    item["errors"].append(f"缺少必需列: {missing}")
                else:
                    for idx, row in enumerate(reader, start=2):
                        item["rows"] += 1
                        for col in REQUIRED_COLUMNS[:-1]:  # temp 允许为空字符串
                            raw_val = row.get(col, "")
                            try:
                                val = float(raw_val)
                            except (TypeError, ValueError):
                                if len(item["errors"]) < 10:
                                    item["errors"].append(f"第 {idx} 行 {col} 非数值: {raw_val!r}")
                                continue
                            if math.isnan(val) or math.isinf(val):
                                if len(item["errors"]) < 10:
                                    item["errors"].append(f"第 {idx} 行 {col} 为 NaN/Inf")
                        temp_val = row.get("temp", "")
                        if temp_val not in (None, ""):
                            try:
                                tv = float(temp_val)
                                if math.isnan(tv) or math.isinf(tv):
                                    item["errors"].append(f"第 {idx} 行 temp 为 NaN/Inf")
                            except (TypeError, ValueError):
                                item["errors"].append(f"第 {idx} 行 temp 非数值: {temp_val!r}")
            if item["rows"] < min_samples:
                item["warnings"].append(f"样本数 {item['rows']} 过少（阈值 {min_samples}）")
        except Exception as exc:
            item["errors"].append(f"CSV 读取失败: {exc}")

        if item["errors"]:
            report["ok"] = False
        report["total_rows"] += item["rows"]
        report["files"].append(item)

    report["label_counts"] = dict(sorted(label_counts.items()))
    report["subject_counts"] = dict(sorted(subject_counts.items()))
    if label_counts:
        max_c, min_c = max(label_counts.values()), min(label_counts.values())
        if min_c > 0 and max_c / min_c > imbalance_ratio:
            report["warnings"].append(
                f"类别文件数不均衡：最多 {max_c} 份 vs 最少 {min_c} 份（比例 {max_c / min_c:.2f} > {imbalance_ratio}）"
            )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="原始采集数据质检（只读，不修改原始文件）")
    parser.add_argument("--data-dir", required=True, help="原始 CSV 所在目录，如 data/raw")
    parser.add_argument("--min-samples", type=int, default=100, help="单文件最少样本数告警阈值")
    parser.add_argument("--imbalance-ratio", type=float, default=3.0, help="类别文件数最大/最小告警比例")
    parser.add_argument("--json-out", default=None, help="可选：把统计报告另存为 JSON 文件（不影响原始数据）")
    args = parser.parse_args(argv)

    report = validate_dataset(args.data_dir, args.min_samples, args.imbalance_ratio)
    print(f"扫描目录: {report['data_dir']} | CSV 文件数: {report['file_count']} | 总行数: {report['total_rows']}")
    print(f"标签分布: {report['label_counts']} | 受试者分布: {report['subject_counts']}")
    for f in report["files"]:
        for err in f["errors"]:
            print(f"[ERROR] {f['csv']}: {err}")
        for warn in f["warnings"]:
            print(f"[WARN]  {f['csv']}: {warn}")
    for warn in report["warnings"]:
        print(f"[WARN] {warn}")
    print("总体结论: 通过基础检查" if report["ok"] else "总体结论: 存在必须处理的错误")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
