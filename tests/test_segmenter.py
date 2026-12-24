import math
import random

from algorithm.segmenter import Segmenter
from common.types import SensorSample


def _make_sample(t_ms: int, ax: float, ay: float, az: float, gx: float = 0.0, gy: float = 0.0, gz: float = 0.0) -> SensorSample:
    return SensorSample(t_ms=t_ms, acc=(ax, ay, az), gyro=(gx, gy, gz), temp=26.0)


def test_idle_motion_idle_produces_segment_and_returns_idle():
    rng = random.Random(3)
    seg = Segmenter()
    segments = []
    t = 0
    # 1 秒静止
    for _ in range(100):
        out = seg.push(_make_sample(t, 16384 * 0 + rng.gauss(0, 25), rng.gauss(0, 25), 16384 + rng.gauss(0, 25), gz=rng.gauss(0, 3)))
        if out is not None:
            segments.append(out)
        t += 10
    assert seg.state == Segmenter.IDLE

    # 0.8 秒运动（幅值数千 LSB 的正弦摆动）
    for i in range(80):
        val = 6000.0 * math.sin(2 * math.pi * i / 25)
        out = seg.push(_make_sample(t, val, 0, 16384, gx=200.0 * math.sin(i / 5)))
        if out is not None:
            segments.append(out)
        t += 10
    # 1.2 秒静止
    for _ in range(120):
        out = seg.push(_make_sample(t, rng.gauss(0, 25), rng.gauss(0, 25), 16384 + rng.gauss(0, 25), gz=rng.gauss(0, 3)))
        if out is not None:
            segments.append(out)
        t += 10

    assert len(segments) >= 1
    assert len(segments[0].samples) >= 15
    assert seg.state == Segmenter.IDLE


def test_max_duration_cuts_and_no_stuck_active():
    seg = Segmenter(min_duration_ms=100, max_duration_ms=500, silence_ms=150, cooldown_ms=100)
    segments = []
    t = 0
    # 先静止建立基线
    for _ in range(20):
        out = seg.push(_make_sample(t, 0, 0, 16384))
        if out:
            segments.append(out)
        t += 10
    # 连续 1 秒不停止的强运动：必须在 max_duration_ms 处强制切出
    for i in range(100):
        out = seg.push(_make_sample(t, 8000 if i % 2 == 0 else -8000, 0, 16384, gx=500))
        if out:
            segments.append(out)
        t += 10
    assert len(segments) == 1
    assert segments[0].reason == "max_duration"
    assert segments[0].end_t_ms - segments[0].start_t_ms <= 500
