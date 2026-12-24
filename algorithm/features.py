from __future__ import annotations

import numpy as np

from common.errors import ModelNotReadyError


def extract_statistical_features(x: np.ndarray) -> np.ndarray:
    """提取统计特征。

    输入约定为 (N, C)：N 为时间采样点数，C 为通道数；也兼容一维 (N,) 视为单通道。
    输出为一维向量，按 [mean(C), std(C), max(C), min(C), ptp(C), rms(C)] 顺序拼接。
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("extract_statistical_features 需要非空 (N, C) 或 (N,) 数组")
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    vmax = arr.max(axis=0)
    vmin = arr.min(axis=0)
    ptp = np.ptp(arr, axis=0)
    rms = np.sqrt(np.mean(arr * arr, axis=0))
    return np.concatenate([mean, std, vmax, vmin, ptp, rms]).astype(np.float64)


def train_baseline_sklearn(X, y, model_type: str = "rf", **kwargs):
    """训练 sklearn 基线分类器；model_type 支持 rf / et / logreg / svm。"""
    try:
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
    except ImportError as exc:
        raise ModelNotReadyError(
            "未安装 scikit-learn 训练依赖，请执行: python -m pip install -r requirements-train.txt"
        ) from exc

    factories = {
        "rf": RandomForestClassifier,
        "et": ExtraTreesClassifier,
        "logreg": LogisticRegression,
        "svm": SVC,
    }
    key = model_type.lower()
    if key not in factories:
        raise ValueError(f"不支持的基线模型类型: {model_type}，可选 {sorted(factories)}")

    defaults = {"random_state": 42} if key in ("rf", "et", "logreg") else {}
    defaults.update(kwargs)
    model = factories[key](**defaults)
    model.fit(np.asarray(X), np.asarray(y))
    return model
