from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SensorSample:
    """一帧传感器数据；默认 acc/gyro 保存解析到的原始数值（LSB），未做物理单位换算或滤波。"""

    t_ms: int
    acc: tuple[float, float, float]
    gyro: tuple[float, float, float]
    temp: float | None = None
    seq: int | None = None

    def as_six_vector(self) -> list[float]:
        return [self.acc[0], self.acc[1], self.acc[2], self.gyro[0], self.gyro[1], self.gyro[2]]


@dataclass(frozen=True)
class Prediction:
    label: str
    display_name: str
    confidence: float
    probs: dict[str, float]
    source: str  # "mock" | "pc" | "stm32"
    timestamp_ms: int


@dataclass
class ParseResult:
    samples: list[SensorSample] = field(default_factory=list)
    status_messages: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
