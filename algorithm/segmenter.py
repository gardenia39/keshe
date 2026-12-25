from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.types import SensorSample


@dataclass
class RawSegment:
    samples: list[SensorSample]
    start_t_ms: int
    end_t_ms: int
    reason: str = ""

    def to_six_array(self) -> np.ndarray:
        if not self.samples:
            return np.empty((0, 6), dtype=np.float64)
        return np.asarray([s.as_six_vector() for s in self.samples], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.samples)


class Segmenter:
    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    COOLDOWN = "COOLDOWN"

    def __init__(self, config: dict | None = None, **overrides) -> None:
        merged: dict = {}
        if config:
            merged.update(config)
            if isinstance(config.get("segmenter"), dict):
                merged.update(config["segmenter"])
        merged.update(overrides)

        def _get(*keys: str, default):
            for key in keys:
                if key in merged and merged[key] is not None:
                    return merged[key]
            return default

        self.energy_threshold = float(_get("energy_threshold", "motion_threshold", "threshold", default=700.0))
        self.min_duration_ms = int(_get("min_duration_ms", default=300))
        self.min_segment_rms = float(_get("min_segment_rms", default=500.0))
        self.max_duration_ms = int(_get("max_duration_ms", default=1800))
        self.silence_ms = int(_get("silence_ms", default=250))
        self.cooldown_ms = int(_get("cooldown_ms", default=150))
        # 短时参考窗：能量取当前 6 轴相对过去 window_ms 均值（而非初始静止姿态）的 RMS 偏离，
        # 静止时手腕换角度只引起短暂过渡，不会长期顶高能量把状态机锁死在 ACTIVE。
        self.window_ms = int(_get("window_ms", default=200))

        if self.energy_threshold <= 0 or self.min_duration_ms <= 0 or self.max_duration_ms <= self.min_duration_ms:
            raise ValueError("invalid segmenter duration or threshold configuration")
        if self.silence_ms <= 0 or self.cooldown_ms < 0 or self.window_ms <= 0 or self.min_segment_rms < 0:
            raise ValueError("silence_ms/window_ms must be positive and cooldown_ms/min_segment_rms must be non-negative")

        self.reset()

    def reset(self) -> None:
        self.state = self.IDLE
        self._hist: list[tuple[int, np.ndarray]] = []
        self._buffer: list[SensorSample] = []
        self._start_t_ms = 0
        self._last_active_t_ms = 0
        self._cooldown_until_t_ms = 0

    def _energy(self, sample: SensorSample) -> float:
        t_ms = int(sample.t_ms)
        vec = np.asarray(sample.as_six_vector(), dtype=np.float64)
        self._hist = [(ht, hv) for ht, hv in self._hist if t_ms - ht <= self.window_ms]
        if self._hist:
            mean_vec = np.mean([hv for _, hv in self._hist], axis=0)
            energy = float(np.sqrt(np.mean((vec - mean_vec) ** 2)))
        else:
            energy = 0.0
        self._hist.append((t_ms, vec))
        return energy

    def _finish_segment(self, end_index_exclusive: int | None, reason: str) -> RawSegment | None:
        samples = self._buffer if end_index_exclusive is None else self._buffer[:end_index_exclusive]
        self._buffer = []
        if not samples:
            return None
        start_t_ms = int(samples[0].t_ms)
        end_t_ms = int(samples[-1].t_ms)
        if end_t_ms - start_t_ms < self.min_duration_ms:
            return None
        arr = np.asarray([s.as_six_vector() for s in samples], dtype=np.float64)
        motion_rms = float(np.sqrt(np.mean((arr - arr.mean(axis=0, keepdims=True)) ** 2)))
        if motion_rms < self.min_segment_rms:
            return None
        return RawSegment(samples=list(samples), start_t_ms=start_t_ms, end_t_ms=end_t_ms, reason=reason)

    def push(self, sample: SensorSample) -> RawSegment | None:
        # 离线数据切片与在线实时分段必须调用本 Segmenter 同一实现，禁止各自维护不同切窗逻辑。
        if self.state == self.COOLDOWN:
            # 冷却期样本明确丢弃，不进入分段缓存；冷却结束后恢复正常状态机。
            if sample.t_ms < self._cooldown_until_t_ms:
                return None
            self.state = self.IDLE

        energy = self._energy(sample)

        if self.state == self.IDLE:
            if energy >= self.energy_threshold:
                self.state = self.ACTIVE
                self._buffer = [sample]
                self._start_t_ms = int(sample.t_ms)
                self._last_active_t_ms = int(sample.t_ms)
            return None

        # ACTIVE
        self._buffer.append(sample)
        if energy >= self.energy_threshold:
            self._last_active_t_ms = int(sample.t_ms)

        duration_ms = int(sample.t_ms) - self._start_t_ms

        if duration_ms >= self.max_duration_ms:
            segment = self._finish_segment(None, reason="max_duration")
            self.state = self.COOLDOWN
            self._cooldown_until_t_ms = int(sample.t_ms) + self.cooldown_ms
            return segment

        if int(sample.t_ms) - self._last_active_t_ms >= self.silence_ms:
            trimmed = [
                idx + 1 for idx, s in enumerate(self._buffer) if s.t_ms <= self._last_active_t_ms
            ]
            cut_idx = trimmed[-1] if trimmed else None
            segment = self._finish_segment(cut_idx, reason="silence") if cut_idx is not None else None
            self.state = self.COOLDOWN
            self._cooldown_until_t_ms = int(sample.t_ms) + self.cooldown_ms
            return segment

        return None

    def flush(self, reason: str = "end_of_stream") -> RawSegment | None:
        """录制结束强制收尾：闭合仍处于 ACTIVE 的分段，避免尾部动作因未等到静默而丢失。"""
        if self.state != self.ACTIVE:
            self._buffer = []
            return None
        segment = self._finish_segment(None, reason=reason)
        self.state = self.IDLE
        self._buffer = []
        self._start_t_ms = 0
        self._last_active_t_ms = 0
        return segment
