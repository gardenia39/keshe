from __future__ import annotations

import csv
import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from common.config import load_classes
from common.errors import ConfigError, ModelNotReadyError
from common.types import SensorSample


def load_csv_segment(csv_path: str | Path) -> tuple[np.ndarray, list[int]]:
    """读取列为 timestamp_ms,ax,ay,az,gx,gy,gz[,temp] 的 CSV，返回 ((N,6) float64, t_ms 列表)。"""
    rows: list[list[float]] = []
    t_list: list[int] = []
    required = ["timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz"]
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [col for col in required if col not in fieldnames]
        if missing:
            raise ValueError(f"CSV 缺少必要列 {missing}: {csv_path}")
        for row in reader:
            t_list.append(int(float(row["timestamp_ms"])))
            rows.append([float(row[col]) for col in required[1:]])
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    return arr, t_list


class GestureDataset:
    """torch Dataset 的延迟包装：未安装 torch 时仍可 import 本模块，实例化时才报错。"""

    def __init__(self, X, y=None, transform=None) -> None:
        try:
            import torch
            from torch.utils.data import Dataset
        except ImportError as exc:
            raise ModelNotReadyError(
                "未安装 PyTorch，无法实例化 GestureDataset，请执行: python -m pip install -r requirements.txt"
            ) from exc

        outer_X = X
        outer_y = y
        outer_transform = transform

        class _TorchGestureDataset(Dataset):
            def __len__(self) -> int:
                return len(outer_X)

            def __getitem__(self, idx: int):
                item = outer_X[idx]
                if outer_transform is not None:
                    item = outer_transform(item)
                item_t = torch.as_tensor(np.asarray(item), dtype=torch.float32)
                if outer_y is None:
                    return item_t
                label = outer_y[idx]
                label_t = torch.as_tensor(label, dtype=torch.long)
                return item_t, label_t

        self._inner = _TorchGestureDataset()
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, idx: int):
        return self._inner[idx]


def stratified_group_split(
    groups: list[Any],
    labels: list[str],
    val_size: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int], list[str]]:
    """按组（文件/session 或受试者）做标签分层划分，返回 (train_idx, val_idx, warnings)。

    同一 group 的所有样本一定落在同一个子集，绝不跨 train/val，避免相邻窗口泄漏。
    """
    if len(groups) != len(labels):
        raise ValueError("groups 与 labels 长度必须一致")
    if not (0.0 <= float(val_size) < 1.0):
        raise ValueError("val_size 必须在 [0, 1) 区间内")
    if not groups:
        return [], [], ["输入分组为空"]

    group_items: dict[Any, list[int]] = {}
    for idx, key in enumerate(groups):
        group_items.setdefault(key, []).append(idx)

    rng = random.Random(seed)
    label_to_groups: dict[str, list[Any]] = {}
    for g, items in group_items.items():
        majority = Counter(labels[i] for i in items).most_common(1)[0][0]
        label_to_groups.setdefault(majority, []).append(g)

    train_groups: set[Any] = set()
    val_groups: set[Any] = set()
    warnings: list[str] = []

    for label in sorted(label_to_groups):
        gs = sorted(label_to_groups[label], key=lambda g: repr(g))
        rng.shuffle(gs)
        n = len(gs)
        if n == 1:
            train_groups.add(gs[0])
            if val_size > 0:
                warnings.append(f"标签 {label!r} 仅有 1 个独立分组，该组只能放入训练集，验证集无此类样本")
            continue

        n_val = min(n - 1, max(1, int(round(n * float(val_size))))) if val_size > 0 else 0
        val_groups.update(gs[:n_val])
        train_groups.update(gs[n_val:])

    if not val_groups and group_items and val_size > 0 and len(group_items) >= 2:
        g0 = sorted(train_groups, key=repr)[0]
        train_groups.discard(g0)
        val_groups.add(g0)
        warnings.append("按标签分层后验证集为空，已从训练集调整 1 个独立分组到验证集")

    train_idx = sorted(i for g, items in group_items.items() if g in train_groups for i in items)
    val_idx = sorted(i for g, items in group_items.items() if g in val_groups for i in items)
    assert set(train_groups).isdisjoint(val_groups)
    return train_idx, val_idx, warnings


@dataclass
class TrainingBundle:
    train_loader: Any
    val_loader: Any
    mean: list[float]
    std: list[float]
    class_labels: list[str]
    stats: dict[str, Any]
    train_groups: list[str] = field(default_factory=list)
    val_groups: list[str] = field(default_factory=list)


def _read_label_meta(csv_path: Path, valid_labels: list[str]) -> dict[str, Any]:
    meta_path = csv_path.with_suffix(".json")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"元数据 JSON 读取失败 {meta_path.name}: {exc}") from exc

    label = meta.get("gesture_label")
    stem = csv_path.stem
    if not label:
        # 兼容 recorder 文件名 {subject}_{label}_{batch}_{ts}.csv 从已知标签中精确匹配
        padded = f"_{stem}_"
        for lbl in sorted(valid_labels, key=len, reverse=True):
            if f"_{lbl}_" in padded:
                label = lbl
                break

    subject = str(meta.get("subject_id") or "unknown")
    if subject == "unknown" and label and f"_{label}_" in f"_{stem}_":
        subject = stem.split(f"_{label}_")[0] or "unknown"
    batch = str(meta.get("batch_id") or "unknown")
    return {
        "label": str(label) if label else "",
        "subject": subject,
        "batch": batch,
        "meta_exists": meta_path.is_file(),
    }


def make_sensor_samples(arr: np.ndarray, t_list: list[int]) -> list[SensorSample]:
    samples: list[SensorSample] = []
    last_t = -1
    for i, row in enumerate(arr):
        t = int(t_list[i]) if i < len(t_list) else i * 100
        if t <= last_t:
            t = last_t + 1
        last_t = t
        samples.append(SensorSample(t_ms=t, acc=(float(row[0]), float(row[1]), float(row[2])), gyro=(float(row[3]), float(row[4]), float(row[5]))))
    return samples


def segment_file_samples(samples: list[SensorSample], segmenter_cfg: dict, training_cfg: dict) -> tuple[list, str]:
    """返回 (segments, 切窗方式说明)。优先用 Segmenter，单试次整段兜底可配置关闭。"""
    from .segmenter import RawSegment, Segmenter

    min_seg = max(1, int(training_cfg.get("min_segment_samples", 4)))
    seg = Segmenter(segmenter_cfg)
    found: list[RawSegment] = []
    for s in samples:
        out = seg.push(s)
        if out is not None and len(out) >= min_seg:
            found.append(out)

    use_segmenter = training_cfg.get("use_segmenter", True)
    if use_segmenter:
        tail = seg.flush()
        if tail is not None and len(tail) >= min_seg:
            found.append(tail)

    if found:
        if training_cfg.get("single_gesture_per_trial", False) and len(found) > 1:
            main_seg = max(found, key=lambda o: (o.end_t_ms - o.start_t_ms, len(o)))
            return [main_seg], "segmenter"
        return found, "segmenter"

    fallback = training_cfg.get("fallback_whole_trial", True)
    if (not use_segmenter or fallback) and len(samples) >= min_seg:
        whole = RawSegment(
            samples=list(samples),
            start_t_ms=int(samples[0].t_ms),
            end_t_ms=int(samples[-1].t_ms),
            reason="whole_trial_fallback" if use_segmenter else "whole_trial_configured",
        )
        return [whole], whole.reason
    return [], "none"


def prepare_training_data(
    data_dir: str | Path,
    cfg: dict,
    batch_size: int = 32,
    classes=None,
) -> TrainingBundle:
    """离线训练数据准备：读 CSV+JSON -> Segmenter 切窗 -> 按组无泄漏分层划分 -> 仅训练集算 mean/std。"""
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise ModelNotReadyError(f"未安装 PyTorch，无法构造 DataLoader。{exc}") from exc

    from .preprocessing import Preprocessor
    from .segmenter import Segmenter

    root = Path(data_dir)
    if not root.is_dir():
        raise ValueError(f"数据目录不存在: {root}")

    classes = classes or load_classes()
    label_set = set(classes.labels)
    ordered_ids = sorted(classes.id_to_label.keys())
    if ordered_ids != list(range(classes.num_classes)):
        raise ConfigError(f"classes.json 的 id 必须从 0 连续编号到 {classes.num_classes - 1}，当前={ordered_ids}")
    class_labels = [classes.id_to_label[i] for i in ordered_ids]
    if int(cfg.get("num_classes", classes.num_classes)) != classes.num_classes:
        raise ConfigError(
            f"模型配置 num_classes={cfg.get('num_classes')} 与 classes.json 类别数 {classes.num_classes} 不一致"
        )

    training_cfg = dict(cfg.get("training") or {})
    group_by = str(training_cfg.get("group_by", "session"))
    val_size = float(training_cfg.get("val_size", 0.2))

    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        raise ValueError(f"在 {root} 下未找到 CSV 数据文件")

    seg_items: list[Any] = []
    label_items: list[str] = []
    group_keys: list[str] = []
    item_noise_sigma: list[np.ndarray] = []
    skipped: list[str] = []
    warnings: list[str] = []
    used_files = 0
    fallback_files = 0
    segmenter_files = 0

    for csv_path in csv_files:
        try:
            info = _read_label_meta(csv_path, classes.labels)
        except ValueError as exc:
            skipped.append(f"{csv_path.name}: {exc}")
            continue
        label = info["label"]
        if not label or label not in label_set:
            skipped.append(f"{csv_path.name}: 无有效标签或标签不在 classes.json ({label!r})")
            continue

        try:
            arr, t_list = load_csv_segment(csv_path)
        except Exception as exc:
            skipped.append(f"{csv_path.name}: CSV 读取失败 ({exc})")
            continue
        samples = make_sensor_samples(arr, t_list)
        segs, mode = segment_file_samples(samples, cfg, training_cfg)
        if not segs:
            skipped.append(f"{csv_path.name}: 有效样本/分段不足（共 {len(samples)} 行），已跳过")
            continue

        rel_name = str(csv_path.relative_to(root))
        used_files += 1
        if mode == "segmenter":
            segmenter_files += 1
        elif mode in ("whole_trial_fallback", "whole_trial_configured"):
            fallback_files += 1

        quiet_n = min(6, len(arr))
        file_sigma = arr[:quiet_n, :6].std(axis=0) if quiet_n >= 2 else np.full(6, 50.0)
        for seg in segs:
            seg_items.append(seg)
            label_items.append(label)
            item_noise_sigma.append(file_sigma)
            if group_by == "subject":
                gk = f"subject:{info['subject']}"
            elif group_by == "batch":
                gk = f"batch:{info['subject']}:{info['batch']}"
            else:
                gk = f"session:{rel_name}"
            group_keys.append(gk)

    if not seg_items:
        raise ModelNotReadyError(
            f"没有可用于训练的标注分段（共扫描 {len(csv_files)} 个 CSV）。跳过明细示例: {skipped[:5]}"
        )

    tr_idx, va_idx, split_warnings = stratified_group_split(
        group_keys,
        label_items,
        val_size=val_size,
        seed=int(training_cfg.get("seed", 42)),
    )
    warnings.extend(split_warnings)

    # 训练集数据扩增：必须在分组划分之后只对 tr_idx 执行，保证增强副本永不落入验证集
    from .augment import augment_segment

    train_aug_copies = max(0, int(training_cfg.get("train_aug_copies", 0)))
    base_train_indices = list(tr_idx)
    train_real_count = len(base_train_indices)
    train_aug_count = 0

    if train_aug_copies > 0 and base_train_indices:
        aug_rng = np.random.RandomState(int(training_cfg.get("seed", 42)) + 1000)
        train_noise_sigma = np.median(np.array([item_noise_sigma[i] for i in base_train_indices]), axis=0)
        for i in base_train_indices:
            src_seg = seg_items[i]
            src_label = label_items[i]
            src_group = group_keys[i]
            for _ in range(train_aug_copies):
                aug_seg = augment_segment(src_seg, src_label, aug_rng, train_noise_sigma)
                seg_items.append(aug_seg)
                label_items.append(src_label)
                group_keys.append(src_group)
                tr_idx.append(len(seg_items) - 1)
                train_aug_count += 1

    if not tr_idx or (val_size > 0 and not va_idx):
        raise ModelNotReadyError(
            f"训练集/验证集样本不足（train={len(tr_idx)}, val={len(va_idx)}）。"
            "默认按录制文件(session)分组防泄漏，每个目标类别建议至少采集 3～5 个独立 CSV 记录。"
        )

    sample_rate = float(cfg.get("sample_rate", 10.0))
    lowpass = cfg.get("lowpass_cutoff_hz")
    lowpass_order = int(cfg.get("lowpass_order", 2))
    median_kernel_size = int(cfg.get("median_kernel_size", 0) or 0)
    remove_baseline = bool(cfg.get("remove_baseline", False))
    in_channels = int(cfg.get("in_channels", 8))
    seq_len = int(cfg.get("seq_len", 128))

    raw_pre = Preprocessor(
        in_channels=in_channels,
        seq_len=seq_len,
        sample_rate=sample_rate,
        lowpass_cutoff_hz=lowpass,
        remove_baseline=remove_baseline,
        lowpass_order=lowpass_order,
        median_kernel_size=median_kernel_size,
    )
    # mean/std 只用真实训练分段统计（扩增副本与验证集均不参与归一化基准）
    train_unnorm = np.stack([raw_pre.transform(seg_items[i]) for i in base_train_indices], axis=0)
    mean_arr = train_unnorm.mean(axis=(0, 2))
    std_arr = train_unnorm.std(axis=(0, 2))
    std_arr = np.where(std_arr < 1e-6, 1.0, std_arr)

    norm_pre = Preprocessor(
        in_channels=in_channels,
        seq_len=seq_len,
        mean=mean_arr,
        std=std_arr,
        sample_rate=sample_rate,
        lowpass_cutoff_hz=lowpass,
        remove_baseline=remove_baseline,
        lowpass_order=lowpass_order,
        median_kernel_size=median_kernel_size,
    )

    def _build_xy(indices: list[int]):
        if not indices:
            return None, None
        X = np.stack([norm_pre.transform(seg_items[i]) for i in indices], axis=0)
        y = [int(classes.label_to_id[label_items[i]]) for i in indices]
        return X, y

    X_tr, y_tr = _build_xy(tr_idx)
    X_va, y_va = _build_xy(va_idx)

    loader_tr = DataLoader(GestureDataset(X_tr, y_tr), batch_size=max(1, int(batch_size)), shuffle=True, drop_last=False)
    loader_va = DataLoader(GestureDataset(X_va, y_va), batch_size=max(1, int(batch_size)), shuffle=False, drop_last=False)

    eff_seg = Segmenter(cfg)
    seg_params_public = {
        "energy_threshold": eff_seg.energy_threshold,
        "min_duration_ms": eff_seg.min_duration_ms,
        "min_segment_rms": eff_seg.min_segment_rms,
        "max_duration_ms": eff_seg.max_duration_ms,
        "silence_ms": eff_seg.silence_ms,
        "cooldown_ms": eff_seg.cooldown_ms,
        "window_ms": eff_seg.window_ms,
    }

    split_groups = {
        "train": sorted({group_keys[i] for i in tr_idx}),
        "val": sorted({group_keys[i] for i in va_idx}),
    }
    assert set(split_groups["train"]).isdisjoint(split_groups["val"])

    stats = {
        "data_dir": str(root),
        "csv_files_total": len(csv_files),
        "csv_files_used": used_files,
        "csv_files_skipped": len(skipped),
        "skipped_examples": skipped[:20],
        "files_segmenter_cut": segmenter_files,
        "files_whole_trial": fallback_files,
        "group_by": group_by,
        "total_unique_groups": len(set(group_keys)),
        "segments_total": len(seg_items),
        "segments_train": len(tr_idx),
        "train_segments_real": train_real_count,
        "train_segments_augmented": train_aug_count,
        "train_aug_copies": train_aug_copies,
        "segments_val": len(va_idx),
        "class_labels": class_labels,
        "train_class_counts": dict(sorted(Counter(label_items[i] for i in tr_idx).items())),
        "val_class_counts": dict(sorted(Counter(label_items[i] for i in va_idx).items())),
        "warnings": warnings,
        "segmenter": seg_params_public,
        "denoise": {
            "median_kernel_size": median_kernel_size,
            "lowpass_cutoff_hz": lowpass,
            "lowpass_order": lowpass_order,
        },
        "group_split_summary": {k: len(v) for k, v in split_groups.items()},
    }
    return TrainingBundle(
        train_loader=loader_tr,
        val_loader=loader_va,
        mean=[float(v) for v in mean_arr.tolist()],
        std=[float(v) for v in std_arr.tolist()],
        class_labels=class_labels,
        stats=stats,
        train_groups=split_groups["train"],
        val_groups=split_groups["val"],
    )
