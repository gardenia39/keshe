from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from common.errors import ConfigError
from common.types import SensorSample

from .segmenter import RawSegment


class Preprocessor:
    """把 RawSegment、SensorSample 序列、(N,6) 或 (N,8) 数组统一转为 (in_channels, seq_len) float32。"""

    def __init__(
        self,
        in_channels: int = 8,
        seq_len: int = 128,
        mean=None,
        std=None,
        sample_rate: float = 100.0,
        lowpass_cutoff_hz: float | None = None,
        remove_baseline: bool = False,
    ) -> None:
        if in_channels not in (6, 8):
            raise ConfigError(f"in_channels 仅支持 6 或 8，当前为 {in_channels}")
        if int(seq_len) <= 0:
            raise ConfigError(f"seq_len 必须为正整数，当前为 {seq_len}")
        if sample_rate <= 0:
            raise ConfigError(f"sample_rate 必须为正数，当前为 {sample_rate}")

        self.in_channels = int(in_channels)
        self.seq_len = int(seq_len)
        self.sample_rate = float(sample_rate)
        self.lowpass_cutoff_hz = None if lowpass_cutoff_hz is None else float(lowpass_cutoff_hz)
        self.remove_baseline = bool(remove_baseline)

        # TODO(IMPL/B): 从训练集所有窗口计算逐通道 mean/std 并写回 model_config.json | 输入: group_split 划分后的训练集预处理前窗口张量 | 输出: Preprocessor 的 mean/std 参数及 configs/model_config.json | 验收: 训练与在线推理加载同一组 mean/std 且长度等于 in_channels，验证/测试集不参与统计
        self.mean = self._check_vector(mean, np.zeros, "mean")
        self.std = self._check_vector(std, np.ones, "std")
        if np.any(self.std == 0):
            raise ConfigError("std 不能包含 0")
        if self.lowpass_cutoff_hz is not None and not (0 < self.lowpass_cutoff_hz < self.sample_rate / 2.0):
            raise ConfigError("lowpass_cutoff_hz 必须在 (0, sample_rate/2) 区间内")

    def _check_vector(self, value, default_factory, name: str) -> np.ndarray:
        arr = default_factory(self.in_channels, dtype=np.float64) if value is None else np.asarray(value, dtype=np.float64)
        if arr.shape != (self.in_channels,):
            raise ConfigError(f"{name} 长度必须为 in_channels={self.in_channels}，当前 shape={arr.shape}")
        return arr

    @classmethod
    def from_model_config(cls, cfg: dict) -> Preprocessor:
        return cls(
            in_channels=int(cfg.get("in_channels", 8)),
            seq_len=int(cfg.get("seq_len", 128)),
            mean=cfg.get("mean"),
            std=cfg.get("std"),
            sample_rate=float(cfg.get("sample_rate", 100.0)),
            lowpass_cutoff_hz=cfg.get("lowpass_cutoff_hz"),
            remove_baseline=bool(cfg.get("remove_baseline", False)),
        )

    def _to_array(self, segment: RawSegment | np.ndarray | Sequence[SensorSample]) -> tuple[np.ndarray, bool]:
        if isinstance(segment, RawSegment):
            items = segment.samples
            arr = np.asarray([s.as_six_vector() for s in items], dtype=np.float64)
            already_eight = False
        elif isinstance(segment, np.ndarray):
            arr = np.asarray(segment, dtype=np.float64)
            already_eight = arr.ndim == 2 and arr.shape[1] == 8
        else:
            items = list(segment)
            if items and isinstance(items[0], SensorSample):
                arr = np.asarray([s.as_six_vector() for s in items], dtype=np.float64)
                already_eight = False
            else:
                arr = np.asarray(items, dtype=np.float64)
                already_eight = arr.ndim == 2 and arr.shape[1] == 8

        if arr.ndim != 2 or arr.shape[1] not in (6, 8):
            raise ConfigError(f"输入数组必须为 (N,6) 或 (N,8)，当前 shape={arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError("输入分段为空，无法预处理")
        return arr, already_eight

    def _lowpass(self, x: np.ndarray) -> np.ndarray:
        # 一阶 RC 因果低通，按时间步推进；离线单段与在线连续流均需明确滤波器状态边界。
        dt = 1.0 / self.sample_rate
        rc = 1.0 / (2.0 * np.pi * float(self.lowpass_cutoff_hz))
        alpha = dt / (rc + dt)
        out = np.empty_like(x, dtype=np.float64)
        out[0] = x[0]
        for i in range(1, len(x)):
            out[i] = out[i - 1] + alpha * (x[i] - out[i - 1])
        return out

    def transform(self, segment: RawSegment | np.ndarray | Sequence[SensorSample]) -> np.ndarray:
        # 离线训练和在线推理必须调用本模块，不能各写一套滤波、重采样或归一化逻辑。
        arr, already_eight = self._to_array(segment)

        # TODO(TUNE/B): 确定低通滤波器类型、截止频率以及离线零相位与在线因果滤波的一致性方案 | 输入: 原始传感器频谱分析与在线分段延迟预算 | 输出: Preprocessor 的 lowpass_cutoff_hz 与 _lowpass 实现 | 验收: 离线训练与在线推理对同一窗口输出最大绝对误差小于约定阈值
        if self.lowpass_cutoff_hz is not None:
            arr = self._lowpass(arr)

        if self.remove_baseline:
            # 逐段减去 6 轴均值：消除重力方向分量（不同朝向/摆放 az 差几万 LSB）与陀螺零偏，避免模型只吃重力基线
            arr = arr.copy()
            arr[:, :6] = arr[:, :6] - arr[:, :6].mean(axis=0, keepdims=True)

        n = arr.shape[0]
        old_x = np.linspace(0.0, 1.0, num=n)
        new_x = np.linspace(0.0, 1.0, num=self.seq_len)
        resampled = np.stack([np.interp(new_x, old_x, arr[:, col]) for col in range(arr.shape[1])], axis=1)

        if already_eight and self.in_channels == 8:
            channels = resampled
        else:
            acc = resampled[:, 0:3]
            gyro = resampled[:, 3:6]
            acc_norm = np.linalg.norm(acc, axis=1, keepdims=True)
            gyro_norm = np.linalg.norm(gyro, axis=1, keepdims=True)
            full = np.concatenate([acc, gyro, acc_norm, gyro_norm], axis=1)
            channels = full if self.in_channels == 8 else full[:, :6]

        normalized = (channels - self.mean) / self.std
        return normalized.T.astype(np.float32, copy=False)

    __call__ = transform
