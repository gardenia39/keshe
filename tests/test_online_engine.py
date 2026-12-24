import threading
import time

from algorithm.segmenter import RawSegment
from common.types import Prediction, SensorSample
from runtime.classifier import BaseClassifier
from runtime.online_engine import REJECTED_LABEL, OnlineEngine


def _segment(n: int = 30) -> RawSegment:
    samples = [
        SensorSample(t_ms=i * 10, acc=(100 * i, 0, 16384), gyro=(0, 0, 0), temp=25.0) for i in range(n)
    ]
    return RawSegment(samples=samples, start_t_ms=0, end_t_ms=(n - 1) * 10, reason="test")


class _FixedClassifier(BaseClassifier):
    def __init__(self, confidence: float, label: str = "left_swipe") -> None:
        self.confidence = confidence
        self.label = label
        self.calls = 0

    def predict(self, features) -> Prediction:
        assert features.shape == (8, 128)
        self.calls += 1
        return Prediction(
            label=self.label,
            display_name="测试标签",
            confidence=self.confidence,
            probs={"left_swipe": self.confidence, "other": 1.0 - self.confidence},
            source="mock",
            timestamp_ms=int(time.time() * 1000),
        )


class _CountingSegmenter:
    def __init__(self, every: int = 5) -> None:
        self.every = every
        self.count = 0

    def push(self, sample: SensorSample):
        self.count += 1
        return _segment() if self.count % self.every == 0 else None


def test_low_confidence_rejection():
    engine = OnlineEngine(
        classifier=_FixedClassifier(0.31),
        segmenter=_CountingSegmenter(),
        confidence_threshold=0.6,
        cooldown_ms=1000,
    )
    event = engine.process_segment(_segment())
    assert event is not None
    assert event.label == REJECTED_LABEL
    assert abs(event.confidence - 0.31) < 1e-6


def test_cooldown_suppresses_repeat_outputs():
    clf = _FixedClassifier(0.95)
    received = []
    engine = OnlineEngine(
        classifier=clf,
        segmenter=_CountingSegmenter(),
        confidence_threshold=0.6,
        cooldown_ms=10000,
        on_result=received.append,
    )
    first = engine.process_segment(_segment())
    second = engine.process_segment(_segment())
    assert first is not None
    assert second is None
    assert len(received) == 1
    assert engine.suppressed_segments == 1


def test_background_thread_start_feed_stop_cleanly():
    received = []
    got_event = threading.Event()

    def _cb(pred):
        received.append(pred)
        got_event.set()

    engine = OnlineEngine(
        classifier=_FixedClassifier(0.9),
        segmenter=_CountingSegmenter(every=5),
        confidence_threshold=0.6,
        cooldown_ms=0,
        on_result=_cb,
    )
    engine.start()
    assert engine.is_running
    for i in range(30):
        engine.feed_sample(SensorSample(t_ms=i * 10, acc=(i, 0, 16384), gyro=(0, 0, 0), temp=25.0))
        time.sleep(0.003)
    assert got_event.wait(timeout=2.0), "后台线程未在规定时间内产生识别回调"
    engine.stop(timeout_s=2.0)
    assert not engine.is_running
