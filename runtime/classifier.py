from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from common.config import PROJECT_ROOT, ClassRegistry, load_classes, load_model_config
from common.errors import ConfigError, ModelNotReadyError
from common.types import Prediction


class BaseClassifier(ABC):
    @abstractmethod
    def predict(self, features: Any) -> Prediction:
        """输入预处理后的特征（默认 shape (C, L) 的数组或张量），输出 Prediction。"""


class MockClassifier(BaseClassifier):
    """确定性模拟分类器：按固定顺序轮换标签，绝不作为真实模型指标依据，source 恒为 mock。"""

    def __init__(
        self,
        classes: ClassRegistry | None = None,
        sequence: list[str] | None = None,
        confidence: float = 0.86,
    ) -> None:
        self.classes = classes or load_classes()
        target_labels = [lbl for lbl in self.classes.labels if lbl != "other"] or list(self.classes.labels)
        self.sequence = sequence or target_labels
        self.confidence = float(confidence)
        self._index = 0

    def predict(self, features: Any = None) -> Prediction:
        label = self.sequence[self._index % len(self.sequence)]
        self._index += 1
        other_labels = [lbl for lbl in self.classes.labels if lbl != label]
        rest_prob = max(0.0, 1.0 - self.confidence)
        per_other = rest_prob / len(other_labels) if other_labels else 0.0
        probs = {lbl: (self.confidence if lbl == label else per_other) for lbl in self.classes.labels}
        # 若 sequence 指向非 classes.json 标签，保留给测试自定义，但概率键仍与配置类别一致
        if label not in probs:
            probs = {lbl: per_other for lbl in self.classes.labels}
            probs[label] = self.confidence
        return Prediction(
            label=label,
            display_name=self.classes.display_name_for(label),
            confidence=self.confidence,
            probs=probs,
            source="mock",
            timestamp_ms=int(time.time() * 1000),
        )


class TorchCNNClassifier(BaseClassifier):
    """真实 1D-CNN 推理外壳；权重或 PyTorch 未就绪时抛 ModelNotReadyError，绝不伪造结果。"""

    def __init__(
        self,
        model_config: dict | None = None,
        weights_path: str | Path | None = None,
        classes: ClassRegistry | None = None,
        device: str = "cpu",
    ) -> None:
        self.cfg = dict(model_config or load_model_config())
        self.classes = classes or load_classes()
        self.device_name = device
        self._validate_config(self.cfg)

        wp = Path(weights_path or self.cfg.get("weights_path", ""))
        if not wp.is_absolute():
            wp = PROJECT_ROOT / wp
        self.weights_path = wp
        if not self.weights_path.is_file():
            raise ModelNotReadyError(
                f"模型文件未就绪：找不到权重文件 {self.weights_path}。请先用 algorithm.train 训练真实模型并生成 model_config.json。"
            )
        try:
            import torch
        except ImportError as exc:
            raise ModelNotReadyError(
                "未安装 PyTorch，无法加载 TorchCNNClassifier；请执行 pip install -r requirements-train.txt"
            ) from exc

        from algorithm.models import build_cnn_model
        from algorithm.preprocessing import Preprocessor

        self._torch = torch
        self.preprocessor = Preprocessor.from_model_config(self.cfg)
        # TODO(CONFIRM/B): 核对预处理器 mean/std、通道顺序、重采样与训练时完全一致，以及 BatchNorm 融合算子在推理端的表现 | 输入: 训练时保存的归一化统计量与模型导出配置 | 输出: model_config.json 的 mean/std 与 preprocessing.py | 验收: 同一验证集片段离线训练脚本与 TorchCNNClassifier 输出的 softmax 概率误差 < 1e-4
        self.model = build_cnn_model(self.cfg)
        try:
            checkpoint = torch.load(str(self.weights_path), map_location=self.device_name, weights_only=True)
        except TypeError:
            checkpoint = torch.load(str(self.weights_path), map_location=self.device_name)
        except Exception as exc:
            raise ModelNotReadyError(f"模型权重读取失败 {self.weights_path}: {exc}") from exc

        state_dict = checkpoint
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    state_dict = checkpoint[key]
                    break
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise ModelNotReadyError(f"模型权重形状与配置不匹配: {exc}") from exc
        self.model.to(self.device_name)
        self.model.eval()

    @staticmethod
    def _validate_config(cfg: dict) -> None:
        for key in ("in_channels", "seq_len", "num_classes"):
            if int(cfg.get(key, 0)) <= 0:
                raise ConfigError(f"模型配置 {key} 必须为正整数，当前={cfg.get(key)}")
        mean = cfg.get("mean") or []
        std = cfg.get("std") or []
        if len(mean) != int(cfg["in_channels"]) or len(std) != int(cfg["in_channels"]):
            raise ConfigError("模型配置 mean/std 长度必须等于 in_channels")

    def predict(self, features: Any) -> Prediction:
        torch = self._torch
        import numpy as np

        arr = features.detach().cpu().numpy() if torch.is_tensor(features) else np.asarray(features, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3 or arr.shape[1] != int(self.cfg["in_channels"]):
            raise ConfigError(f"模型输入期望 (B, {self.cfg['in_channels']}, L)，实际 {arr.shape}")

        tensor = torch.as_tensor(arr, dtype=torch.float32, device=self.device_name)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(tensor)
            probs_tensor = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()

        labels_order = self.cfg.get("class_labels")
        if isinstance(labels_order, list) and len(labels_order) == len(probs_tensor):
            probs = {str(labels_order[i]): float(probs_tensor[i]) for i in range(len(probs_tensor))}
        else:
            label_to_id = self.classes.label_to_id
            ordered_ids = sorted(label_to_id.values())
            probs = {self.classes.id_to_label[i]: float(probs_tensor[i]) for i in ordered_ids if i < len(probs_tensor)}
        best_label = max(probs, key=lambda k: probs[k])
        return Prediction(
            label=best_label,
            display_name=self.classes.display_name_for(best_label),
            confidence=float(probs[best_label]),
            probs=probs,
            source="pc",
            timestamp_ms=int(time.time() * 1000),
        )
