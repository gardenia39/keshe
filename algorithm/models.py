from __future__ import annotations

from common.errors import ModelNotReadyError


def build_cnn_model(config: dict | None = None):
    """构建轻量 VGG 风格 1D-CNN，输入 (B, in_channels=8, seq_len=128)，输出 (B, num_classes)。"""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ModelNotReadyError(
            "未安装 PyTorch，无法构建 CNN 模型，请执行: python -m pip install -r requirements-train.txt"
        ) from exc

    config = config or {}
    in_channels = int(config.get("in_channels", 8))
    num_classes = int(config.get("num_classes", 6))
    dropout = float(config.get("dropout", 0.3))

    # TODO(CONFIRM/A,B): 核对导出 ONNX/嵌入式模型算子是否被 X-CUBE-AI 或 STM32 工具链支持 | 输入: 训练导出的 ONNX 模型与目标 STM32Cube.AI 版本支持算子列表 | 输出: build_cnn_model 网络结构或 ONNX 导出脚本 | 验收: 模型在目标工具链成功转换且无未支持算子，必要时将 BatchNorm 融合进 Conv1d 并用固定窗口平均池化替代 AdaptiveAvgPool1d

    class GestureCNN1D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            channel_seq = [16, 32, 64, 64]
            blocks = []
            prev_c = in_channels
            for out_c in channel_seq:
                blocks.append(
                    nn.Sequential(
                        nn.Conv1d(prev_c, out_c, kernel_size=5, padding=2),
                        nn.BatchNorm1d(out_c),
                        nn.ReLU(inplace=True),
                        nn.MaxPool1d(2),
                    )
                )
                prev_c = out_c
            self.features = nn.Sequential(*blocks)
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            x = self.features(x)
            return self.classifier(x)

    model = GestureCNN1D()
    _ = torch
    return model
