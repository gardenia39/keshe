from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from common.config import CONFIG_DIR, PROJECT_ROOT, load_model_config
from common.errors import ConfigError, ModelNotReadyError

from .dataset import TrainingBundle, prepare_training_data
from .evaluate import compute_metrics, save_confusion_matrix_plot, save_metrics_json
from .models import build_cnn_model

INSTALL_HINT = "请先安装训练依赖: ./.venv/Scripts/python.exe -m pip install -r requirements-train.txt"


def _import_torch():
    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Subset
    except ImportError:
        return None
    return torch, F, DataLoader, Subset


def _prepare_loaders(data_dir: Path, cfg: dict, batch_size: int, allow_synthetic: bool = False):
    """兼容原接口：返回 (train_loader, val_loader)。完整产物（mean/std/test_loader/统计）见 prepare_training_data。"""
    bundle = prepare_training_data(data_dir, cfg, batch_size=batch_size, allow_synthetic=allow_synthetic)
    return bundle.train_loader, bundle.val_loader


def _fit_loop(model, train_loader, val_loader, epochs: int, device, best_ckpt_path: Path, lr: float = 1e-3) -> None:
    import torch
    import torch.nn as nn

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    best_val_loss = float("inf")
    best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(epochs) + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0
        for xb, yb in train_loader:
            xb = xb.to(device=device, dtype=torch.float32)
            yb = yb.to(device=device, dtype=torch.long)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * xb.size(0)
            train_correct += int((logits.argmax(dim=1) == yb).sum().item())
            train_count += xb.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device=device, dtype=torch.float32)
                yb = yb.to(device=device, dtype=torch.long)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += float(loss.item()) * xb.size(0)
                val_correct += int((logits.argmax(dim=1) == yb).sum().item())
                val_count += xb.size(0)

        train_loss = train_loss_sum / max(train_count, 1)
        val_loss = val_loss_sum / max(val_count, 1)
        train_acc = train_correct / max(train_count, 1)
        val_acc = val_correct / max(val_count, 1)
        print(
            f"epoch {epoch}/{epochs}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_count > 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt_path)

    if not best_ckpt_path.is_file():
        # 兜底保证导出文件存在（仅在极端 NaN loss 等情况下触发），并在日志中如实说明非 best-val 权重
        torch.save(model.state_dict(), best_ckpt_path)
        print(f"[warn] 未触发验证集最优保存，已回退保存最后一轮权重: {best_ckpt_path}")
    else:
        print(f"训练结束，best 权重保存于: {best_ckpt_path}")


def _evaluate_loader(model, loader, device) -> tuple[list[int], list[int]]:
    import torch

    y_true: list[int] = []
    y_pred: list[int] = []
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_true.extend(int(v) for v in yb.tolist())
            y_pred.extend(int(v) for v in preds)
    return y_true, y_pred


def _load_state_dict(torch, ckpt_path: Path, device):
    try:
        return torch.load(str(ckpt_path), map_location=device, weights_only=True)
    except TypeError:
        return torch.load(str(ckpt_path), map_location=device)


def _register_model_in_readme(models_dir: Path, row: dict) -> None:
    readme_path = models_dir / "README.md"
    existing = readme_path.read_text(encoding="utf-8") if readme_path.exists() else "# models/\n"
    marker = "## 训练版本登记表（训练脚本自动追加）"
    if marker not in existing:
        header = (
            "\n\n" + marker + "\n\n"
            "| 时间 | 模型版本 | 权重文件 | 训练/验证样本 | 验证准确率 | 验证 macro F1 | 配置快照 |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
        )
        existing = existing.rstrip() + header
    line = (
        f"| {row['time']} | {row['model_version']} | `{row['weights_file']}` | "
        f"{row['train_samples']}/{row['val_samples']} | {row['val_accuracy']:.4f} | "
        f"{row['val_macro_f1']:.4f} | `{row['config_snapshot']}` |\n"
    )
    readme_path.write_text(existing.rstrip("\n") + "\n" + line, encoding="utf-8")


def _run_dry_run(cfg: dict, batch_size: int) -> int:
    torch_bundle = _import_torch()
    if torch_bundle is None:
        print(
            f"[train --dry-run] PyTorch is not installed (missing torch); dry-run skipped. {INSTALL_HINT}",
            file=sys.stderr,
        )
        return 2
    torch = torch_bundle[0]
    torch.manual_seed(0)
    try:
        model = build_cnn_model(cfg)
    except ModelNotReadyError as exc:
        print(f"[train --dry-run] {exc}。{INSTALL_HINT}", file=sys.stderr)
        return 2

    in_channels = int(cfg.get("in_channels", 8))
    seq_len = int(cfg.get("seq_len", 128))
    num_classes = int(cfg.get("num_classes", 6))
    x = torch.randn(batch_size, in_channels, seq_len)
    target = torch.randint(0, num_classes, (batch_size,))
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, target)
    model.zero_grad()
    loss.backward()
    has_grad = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    print(
        f"[dry-run] input_shape={tuple(x.shape)} output_shape={tuple(logits.shape)} "
        f"expected_output={(batch_size, num_classes)} backward_ok={has_grad} loss={loss.item():.4f}"
    )
    return 0 if logits.shape == (batch_size, num_classes) and has_grad else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="1D-CNN 手势模型训练入口")
    parser.add_argument("--config", default=None, help="模型/训练配置文件路径")
    parser.add_argument("--model-config", default=None, help="模型配置文件路径（兼容参数）")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "raw"), help="原始采集 CSV 目录（含同名 .json）")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "models"), help="权重与评估产物输出目录")
    parser.add_argument(
        "--model-config-out",
        default=str(CONFIG_DIR / "model_config.json"),
        help="训练后写入的活动模型配置路径（供上位机与 TorchCNNClassifier 自动加载）",
    )
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=32, help="批大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--train-aug-copies",
        type=int,
        default=None,
        help="每个训练集真实分段额外生成的训练集扩增副本数（只作用于训练集，验证/测试集保持纯真实数据；默认读配置 training.train_aug_copies）",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="允许把 sidecar 标记为 simulator 的合成数据混入训练（默认禁止，仅离线算法调试使用）",
    )
    parser.add_argument("--dry-run", action="store_true", help="随机输入前向+反向维度自测，不读取真实数据")
    return parser


def run_training(args: argparse.Namespace) -> int:
    torch_bundle = _import_torch()
    if torch_bundle is None:
        print(f"[train] 未安装 PyTorch，无法开始训练。{INSTALL_HINT}", file=sys.stderr)
        return 2
    torch = torch_bundle[0]

    cfg = dict(load_model_config(args.model_config or args.config))
    if args.train_aug_copies is not None:
        train_cfg = dict(cfg.get("training") or {})
        train_cfg["train_aug_copies"] = max(0, int(args.train_aug_copies))
        cfg["training"] = train_cfg
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    config_out = Path(args.model_config_out)

    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    try:
        bundle: TrainingBundle = prepare_training_data(
            data_dir,
            cfg,
            batch_size=args.batch_size,
            allow_synthetic=bool(args.allow_synthetic),
        )
    except (ValueError, ConfigError, ModelNotReadyError) as exc:
        print(f"[train] 数据准备失败，未启动训练也未生成权重: {exc}", file=sys.stderr)
        return 1

    st = bundle.stats
    print(
        f"[train] 数据就绪：CSV 使用 {st['csv_files_used']}/{st['csv_files_total']}（跳过 {st['csv_files_skipped']}，"
        f"其中排除模拟器 {st['simulator_files_excluded']}）；分段器切出文件数 {st['files_segmenter_cut']}，"
        f"整试次兜底文件数 {st['files_whole_trial']}"
    )
    print(
        f"[train] 分组方式={st['group_by']}（独立组 train/val/test="
        f"{st['group_split_summary']['train']}/{st['group_split_summary']['val']}/{st['group_split_summary']['test']}），"
        f"分段样本数 train/val/test={st['segments_train']}/{st['segments_val']}/{st['segments_test']}"
    )
    synth_base = int(st.get("train_segments_synthetic_base", 0))
    base_total = int(st["train_segments_real"]) + synth_base
    if synth_base > 0:
        print(
            f"[train] 基础训练段构成：真实训练分段 {st['train_segments_real']} + 拟合合成替补 {synth_base} = {base_total} 个基础段"
            "（合成替补已强制只进训练集，验证/测试集 100% 为真实录制）"
        )
    extra_aug = int(st.get("train_target_extra_augmented", 0))
    if st.get("train_aug_copies", 0) > 0 or extra_aug > 0:
        print(
            f"[train] 训练集扩增（仅训练集，验证/测试集 100% 真实）：基础训练段 {base_total} 个 + 常规扩增 {st['train_segments_augmented']} 个"
            f"（每基础段 +{st.get('train_aug_copies', 0)}）+ 目标类专项扩增 {extra_aug} 个"
            f"（配置 {st.get('class_extra_aug', {})}）= 最终训练样本合计 {st['segments_train']}"
        )
    print(f"[train] 训练集类别分布: {st['train_class_counts']} | 验证集: {st['val_class_counts']}")
    dn = st.get("denoise") or {}
    if dn.get("median_kernel_size") or dn.get("lowpass_cutoff_hz"):
        print(
            f"[train] 数据去噪已启用：中值滤波窗口 {dn.get('median_kernel_size')}，"
            f"Butterworth 零相位低通截止 {dn.get('lowpass_cutoff_hz')} Hz（阶数 {dn.get('lowpass_order')}，训练/在线/离线共用）"
        )
    for w in st["warnings"]:
        print(f"[train][warn] {w}")
    if st["skipped_examples"]:
        print(f"[train] 跳过文件示例（前 {len(st['skipped_examples'])} 条）: {st['skipped_examples'][:3]}")

    ts = time.strftime("%Y%m%d_%H%M%S")
    model_version = f"cnn1d_{ts}"
    best_ckpt_path = output_dir / f"{model_version}.pt"
    model_cfg_out = dict(cfg)
    model_cfg_out["in_channels"] = int(cfg.get("in_channels", 8))
    model_cfg_out["seq_len"] = int(cfg.get("seq_len", 128))
    model_cfg_out["num_classes"] = len(bundle.class_labels)
    model_cfg_out["mean"] = [0.0] * model_cfg_out["in_channels"]
    model_cfg_out["std"] = [1.0] * model_cfg_out["in_channels"]
    model_cfg_out["class_labels"] = bundle.class_labels

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_cnn_model(model_cfg_out).to(device)
    lr = float((cfg.get("training") or {}).get("lr", 1e-3))
    _fit_loop(model, bundle.train_loader, bundle.val_loader, args.epochs, device, best_ckpt_path, lr=lr)

    model.load_state_dict(_load_state_dict(torch, best_ckpt_path, device), strict=True)
    y_true, y_pred = _evaluate_loader(model, bundle.val_loader, device)
    val_labels_str = [bundle.class_labels[i] for i in y_true]
    pred_labels_str = [bundle.class_labels[i] for i in y_pred]
    metrics = compute_metrics(val_labels_str, pred_labels_str, bundle.class_labels)

    metrics_json = save_metrics_json(metrics, output_dir / f"{model_version}_val_metrics.json")
    cm_png = save_confusion_matrix_plot(metrics, output_dir / f"{model_version}_val_confusion_matrix.png")

    try:
        rel_weights = best_ckpt_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        rel_weights = str(best_ckpt_path.resolve())
    # 若 model_config.json 放在非默认目录（如测试临时目录），相对路径基准仍是 PROJECT_ROOT，见 TorchCNNClassifier
    model_cfg_out.update(
        {
            "model_version": model_version,
            "mean": bundle.mean,
            "std": bundle.std,
            "class_labels": bundle.class_labels,
            "weights_path": rel_weights,
            "segmenter": st["segmenter"],
            "denoise": st.get("denoise", {}),
            "trained_at": ts,
            "data_dir": str(data_dir),
            "training_summary": {
                "seed": seed,
                "epochs": int(args.epochs),
                "batch_size": int(args.batch_size),
                "group_by": st["group_by"],
                "train_segments": st["segments_train"],
                "train_segments_real": st.get("train_segments_real", st["segments_train"]),
                "train_segments_synthetic_base": st.get("train_segments_synthetic_base", 0),
                "train_segments_augmented": st.get("train_segments_augmented", 0),
                "train_aug_copies": st.get("train_aug_copies", 0),
                "train_target_extra_augmented": st.get("train_target_extra_augmented", 0),
                "class_extra_aug": st.get("class_extra_aug", {}),
                "val_segments": st["segments_val"],
                "allow_synthetic": bool(args.allow_synthetic),
                "val_accuracy": metrics["accuracy"],
                "val_macro_f1": metrics["macro_f1"],
            },
        }
    )

    config_out.parent.mkdir(parents=True, exist_ok=True)
    if config_out.is_file():
        backup = config_out.with_suffix(f".backup_{ts}.json")
        shutil.copy2(config_out, backup)
        print(f"[train] 旧活动配置已备份到: {backup}")
    config_out.write_text(json.dumps(model_cfg_out, ensure_ascii=False, indent=2), encoding="utf-8")

    cfg_snapshot = output_dir / f"{model_version}_config_snapshot.json"
    shutil.copy2(config_out, cfg_snapshot)

    try:
        weights_label = str(best_ckpt_path.resolve().relative_to(output_dir.resolve()))
    except ValueError:
        weights_label = str(best_ckpt_path)
    try:
        snap_label = str(cfg_snapshot.resolve().relative_to(output_dir.resolve()))
    except ValueError:
        snap_label = str(cfg_snapshot)
    _register_model_in_readme(
        output_dir,
        {
            "time": ts,
            "model_version": model_version,
            "weights_file": weights_label,
            "train_samples": st["segments_train"],
            "val_samples": st["segments_val"],
            "val_accuracy": float(metrics["accuracy"]),
            "val_macro_f1": float(metrics["macro_f1"]),
            "config_snapshot": snap_label,
        },
    )

    print(f"[train] 验证集真实指标：accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} (n={metrics['num_samples']})")
    print(f"[train] 已写入活动配置: {config_out}（上位机重启或点击“加载/刷新真实模型”即可自动加载）")
    print(f"[train] 权重: {best_ckpt_path} | 指标: {metrics_json} | 混淆矩阵: {cm_png}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.dry_run:
        cfg = load_model_config(args.model_config or args.config)
        return _run_dry_run(cfg, args.batch_size)
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
