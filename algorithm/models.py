from __future__ import annotations

from common.errors import ModelNotReadyError


def build_cnn_model(config: dict | None = None):
    """构建轻量 VGG 风格 1D-CNN（VNet），输入 (B, 8, 128)，输出 (B, 6)，与原权重 100% 兼容。"""
    _ = config
    try:
        import torch.nn as nn
    except ImportError as exc:
        raise ModelNotReadyError(
            "未安装 PyTorch，无法构建 CNN 模型，请执行: python -m pip install -r requirements.txt"
        ) from exc

    class VNet(nn.Module):
        def __init__(self) -> None:
            super(VNet, self).__init__()

            # 4 个 VGG 风格卷积块（展开写法，层索引与原模型完全一致，旧权重可直接通用）
            self.features = nn.Sequential(
                # 第 1 卷积块：8 -> 16
                nn.Sequential(
                    nn.Conv1d(8, 16, kernel_size=5, padding=2),
                    nn.BatchNorm1d(16),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(2),
                ),
                # 第 2 卷积块：16 -> 32
                nn.Sequential(
                    nn.Conv1d(16, 32, kernel_size=5, padding=2),
                    nn.BatchNorm1d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(2),
                ),
                # 第 3 卷积块：32 -> 64
                nn.Sequential(
                    nn.Conv1d(32, 64, kernel_size=5, padding=2),
                    nn.BatchNorm1d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(2),
                ),
                # 第 4 卷积块：64 -> 64
                nn.Sequential(
                    nn.Conv1d(64, 64, kernel_size=5, padding=2),
                    nn.BatchNorm1d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(2),
                ),
            )

            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(64, 6),
            )

        def forward(self, x):
            x = self.features(x)
            return self.classifier(x)

    return VNet()
