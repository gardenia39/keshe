from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from common.errors import ConfigError
from common.types import SensorSample

from .segmenter import RawSegment


class Preprocessor:
    """把 RawSegment、SensorSample 序列、(N,6) 或 (N,8) 数组统一转为 (in_channels, seq_len) float32。

    预处理顺序：中值滤波去毛刺（时域）-> 零相位 Butterworth 低通滤波（频域）-> 去基线 -> 重采样 -> 幅值模长通道 -> 归一化。
    训练、在线分段推理与离线文件识别都在切出完整分段后调用本类，因此离线/在线输出完全一致。
    """

    def __init__(
        self,
        in_channels: int = 8,
        seq_len: int = 128,
        mean=None,
        std=None,
        sample_rate: float = 100.0,
        lowpass_cutoff_hz: float | None = None,
        remove_baseline: bool = False,
        lowpass_order: int = 2,
        median_kernel_size: int = 0,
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
        self.lowpass_order = int(lowpass_order)
        self.median_kernel_size = int(median_kernel_size or 0)

        self.mean = self._check_vector(mean, np.zeros, "mean")
        self.std = self._check_vector(std, np.ones, "std")
        if np.any(self.std == 0):
            raise ConfigError("std 不能包含 0")
        if self.lowpass_cutoff_hz is not None and not (0 < self.lowpass_cutoff_hz < self.sample_rate / 2.0):
            raise ConfigError("lowpass_cutoff_hz 必须在 (0, sample_rate/2) 区间内")
        if self.lowpass_order < 1:
            raise ConfigError(f"lowpass_order 必须为正整数，当前为 {self.lowpass_order}")
        if self.median_kernel_size < 0 or (self.median_kernel_size > 0 and self.median_kernel_size % 2 == 0):
            raise ConfigError(f"median_kernel_size 必须为 0 或正奇数，当前为 {self.median_kernel_size}")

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
            lowpass_order=int(cfg.get("lowpass_order", 2)),
            median_kernel_size=int(cfg.get("median_kernel_size", 0) or 0),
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

    def denoise_raw(self, x6: np.ndarray) -> np.ndarray:
        """仅执行中值+低通去噪，不做去基线/重采样/归一化，便于与原始信号逐点对比绘图。"""
        out = np.array(x6, dtype=np.float64, copy=True)
        if self.median_kernel_size >= 3 and out.shape[0] >= 3:
            from scipy.ndimage import median_filter

            out = median_filter(out, size=(self.median_kernel_size, 1), mode="nearest")
        if self.lowpass_cutoff_hz is not None and out.shape[0] >= 4:
            from scipy.signal import butter, sosfiltfilt

            sos = butter(self.lowpass_order, float(self.lowpass_cutoff_hz) / (self.sample_rate / 2.0), btype="low", output="sos")
            padlen = min(out.shape[0] - 1, 3 * (2 * len(sos) + 1))
            out = sosfiltfilt(sos, out, axis=0, padtype="odd", padlen=padlen)
        return out

    def _denoise(self, x6: np.ndarray) -> np.ndarray:
        return self.denoise_raw(x6)

    def transform(self, segment: RawSegment | np.ndarray | Sequence[SensorSample]) -> np.ndarray:
        arr, _already_eight = self._to_array(segment)
        arr6 = self._denoise(arr[:, :6])

        if self.remove_baseline:
            arr6 = arr6 - arr6.mean(axis=0, keepdims=True)

        n = arr6.shape[0]
        old_x = np.linspace(0.0, 1.0, num=n)
        new_x = np.linspace(0.0, 1.0, num=self.seq_len)
        resampled = np.stack([np.interp(new_x, old_x, arr6[:, col]) for col in range(6)], axis=1)

        if self.in_channels == 8:
            acc = resampled[:, 0:3]
            gyro = resampled[:, 3:6]
            acc_norm = np.linalg.norm(acc, axis=1, keepdims=True)
            gyro_norm = np.linalg.norm(gyro, axis=1, keepdims=True)
            channels = np.concatenate([acc, gyro, acc_norm, gyro_norm], axis=1)
        else:
            channels = resampled

        normalized = (channels - self.mean) / self.std
        return normalized.T.astype(np.float32, copy=False)

    __call__ = transform


def compute_denoise_metrics(raw6: np.ndarray, filt6: np.ndarray, sample_rate: float, cutoff_hz: float | None) -> dict:
    """对比去噪前后信号：高频能量抑制率、一阶差分粗糙度下降率、相关性与相位延迟。"""
    import numpy as np

    raw = np.asarray(raw6, dtype=np.float64)
    filt = np.asarray(filt6, dtype=np.float64)
    if raw.shape != filt.shape or raw.ndim != 2 or raw.shape[0] < 2:
        raise ValueError("raw6 与 filt6 必须为相同形状的 (N, 6) 非空数组")

    raw_ac = raw - raw.mean(axis=0, keepdims=True)
    filt_ac = filt - filt.mean(axis=0, keepdims=True)

    d_raw = np.diff(raw, axis=0)
    d_filt = np.diff(filt, axis=0)
    rough_raw = float(np.sqrt(np.mean(d_raw ** 2)))
    rough_filt = float(np.sqrt(np.mean(d_filt ** 2)))
    rough_red = (1.0 - rough_filt / rough_raw) if rough_raw > 1e-9 else None

    hf_red = None
    if cutoff_hz is not None and sample_rate > 0:
        freqs = np.fft.rfftfreq(raw.shape[0], d=1.0 / sample_rate)
        e_raw = float(np.sum(np.abs(np.fft.rfft(raw_ac, axis=0))[freqs > cutoff_hz] ** 2))
        e_filt = float(np.sum(np.abs(np.fft.rfft(filt_ac, axis=0))[freqs > cutoff_hz] ** 2))
        if e_raw > 1e-9:
            hf_red = 1.0 - e_filt / e_raw

    r0, r1 = raw_ac.ravel(), filt_ac.ravel()
    corr = float(np.corrcoef(r0, r1)[0, 1]) if np.std(r0) > 1e-9 and np.std(r1) > 1e-9 else 1.0

    main_ch = int(np.argmax(np.var(raw_ac, axis=0)))
    a, b = raw_ac[:, main_ch], filt_ac[:, main_ch]
    n = len(a)
    cc = np.correlate(b, a, mode="full")
    lag_samples = int(np.argmax(cc)) - (n - 1)
    lag_ms = (lag_samples * 1000.0 / sample_rate) if sample_rate > 0 else 0.0

    return {
        "hf_reduction": hf_red,
        "roughness_reduction": rough_red,
        "corr": corr,
        "lag_ms": float(lag_ms),
    }
