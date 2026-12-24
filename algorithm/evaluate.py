from __future__ import annotations

import json
from pathlib import Path

from common.errors import ModelNotReadyError


def compute_metrics(y_true, y_pred, labels) -> dict:
    """计算混淆矩阵（list[N][N]，行=真实，列=预测）与每类 P/R/F1/support。

    约定：precision、recall 或 f1 的分母为 0 时该项记 0.0，macro_f1 为各类 f1（含 0.0）的算术平均。
    所有数值均由真实 y_true 与 y_pred 计算，绝不写死。
    """
    label_list = list(labels)
    n_classes = len(label_list)
    label_to_idx = {label: idx for idx, label in enumerate(label_list)}

    truth = list(y_true)
    pred = list(y_pred)
    if len(truth) != len(pred):
        raise ValueError(f"y_true 与 y_pred 长度不一致: {len(truth)} != {len(pred)}")

    cm = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for t, p in zip(truth, pred):
        if t not in label_to_idx or p not in label_to_idx:
            raise ValueError(f"标签不在 labels 列表中: true={t!r}, pred={p!r}")
        cm[label_to_idx[t]][label_to_idx[p]] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    total_correct = 0
    for i, label in enumerate(label_list):
        tp = cm[i][i]
        total_correct += tp
        support = sum(cm[i])
        predicted = sum(cm[row][i] for row in range(n_classes))
        precision = tp / (tp + (predicted - tp)) if predicted > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_values.append(f1)
        per_class[str(label)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    total = len(truth)
    return {
        "labels": [str(label) for label in label_list],
        "confusion_matrix": cm,
        "per_class": per_class,
        "macro_f1": sum(f1_values) / n_classes if n_classes > 0 else 0.0,
        "accuracy": total_correct / total if total > 0 else 0.0,
        "num_samples": total,
    }


def save_confusion_matrix_plot(metrics: dict, out_path) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ModelNotReadyError(
            "未安装 matplotlib，无法绘制混淆矩阵，请执行: python -m pip install -r requirements-train.txt"
        ) from exc

    cm = metrics["confusion_matrix"]
    labels = metrics.get("labels") or list(metrics.get("per_class", {}).keys())
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="True",
        title=f"Confusion Matrix (macro F1={metrics.get('macro_f1', 0.0):.4f})",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = max((max(row) for row in cm), default=0) / 2.0
    for i, row in enumerate(cm):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", color="white" if value > threshold else "black")
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)
    return path


def save_metrics_json(metrics: dict, out_path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return path
