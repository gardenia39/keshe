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

        # TODO(TUNE/B): 用实物静态噪声与真实手势统计标定运动能量阈值及六轴基线偏离权重 | 输入: data/raw 下静态噪声与六类手势原始录制 | 输出: Segmenter 的 energy_threshold 参数与 configs 中的分段配置 | 验收: sigma 约 30 LSB 的静态噪声不误触发，目标手势触发召回率不低于 95%
        self.energy_threshold = float(_get("energy_threshold", "motion_threshold", "threshold", default=500.0))
        # TODO(TUNE/B): 标定最短有效手势时长以过滤抖动和短促碰撞 | 输入: 离线标注手势起止时间与短噪声片段时长分布 | 输出: Segmenter 的 min_duration_ms 参数 | 验收: 真实短手势不被误删且脉冲噪声被滤除
        self.min_duration_ms = int(_get("min_duration_ms", default=150))
        # TODO(TUNE/B): 标定最长分段时长以匹配画圆等慢手势并限制缓存大小 | 输入: 六类手势时长分布与模型 seq_len 重采样需求 | 输出: Segmenter 的 max_duration_ms 参数 | 验收: 超时长手势能强制切出且正常手势不被频繁截断
        self.max_duration_ms = int(_get("max_duration_ms", default=1500))
        # TODO(TUNE/B): 标定尾部静默判停时长以兼顾分段延迟与手势内短暂停顿 | 输入: 手势内部停顿间隔与手势间静默间隔统计 | 输出: Segmenter 的 silence_ms 参数 | 验收: 单次手势不被内部停顿切碎且结束后 silence_ms 内闭合分段
        self.silence_ms = int(_get("silence_ms", default=200))
        self.cooldown_ms = int(_get("cooldown_ms", default=500))

        if self.energy_threshold <= 0 or self.min_duration_ms <= 0 or self.max_duration_ms <= self.min_duration_ms:
            raise ValueError("invalid segmenter duration or threshold configuration")
        if self.silence_ms <= 0 or self.cooldown_ms < 0:
            raise ValueError("silence_ms must be positive and cooldown_ms must be non-negative")

        self.baseline_alpha = float(_get("baseline_alpha", default=0.05))
        self.reset()

    def reset(self) -> None:
        self.state = self.IDLE
        self._baseline: np.ndarray | None = None
        self._buffer: list[SensorSample] = []
        self._start_t_ms = 0
        self._last_active_t_ms = 0
        self._cooldown_until_t_ms = 0

    def _energy(self, sample: SensorSample) -> float:
        vec = np.asarray(sample.as_six_vector(), dtype=np.float64)
        if self._baseline is None:
            return 0.0
        # 6 轴相对基线的均方根偏离：静止噪声 sigma≈30 LSB 时能量约 30 LSB。
        return float(np.sqrt(np.mean((vec - self._baseline) ** 2)))

    def _finish_segment(self, end_index_exclusive: int | None, reason: str) -> RawSegment | None:
        samples = self._buffer if end_index_exclusive is None else self._buffer[:end_index_exclusive]
        self._buffer = []
        if not samples:
            return None
        start_t_ms = int(samples[0].t_ms)
        end_t_ms = int(samples[-1].t_ms)
        if end_t_ms - start_t_ms < self.min_duration_ms:
            return None
        return RawSegment(samples=list(samples), start_t_ms=start_t_ms, end_t_ms=end_t_ms, reason=reason)

    def push(self, sample: SensorSample) -> RawSegment | None:
        # 离线数据切片与在线实时分段必须调用本 Segmenter 同一实现，禁止各自维护不同切窗逻辑。
        vec = np.asarray(sample.as_six_vector(), dtype=np.float64)
        if self._baseline is None:
            self._baseline = vec.copy()

        if self.state == self.COOLDOWN:
            # 冷却期样本明确丢弃，不进入分段缓存，也不更新基线；冷却结束后恢复正常状态机。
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
            else:
                alpha = self.baseline_alpha
                self._baseline = (1.0 - alpha) * self._baseline + alpha * vec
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
