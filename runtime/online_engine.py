from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable

from common.config import load_model_config
from common.types import Prediction, SensorSample
from runtime.classifier import BaseClassifier

REJECTED_LABEL = "rejected"
REJECTED_DISPLAY = "未识别（低置信度拒识）"


class OnlineEngine:
    """后台在线推理流水线：有界队列 -> Segmenter -> Preprocessor -> BaseClassifier。

    行为约定（详见 docs/interfaces.md）：
    - 队列满时丢弃新到样本并累加 dropped_samples，保护 UI 不卡顿；
    - 分段产出后，置信度低于 confidence_threshold 时发出 label="rejected" 的拒识事件（置信度字段保留原值）；
    - 每次发出事件（含拒识事件）后进入 cooldown_ms 冷却，冷却期内的新片段被抑制并计数；
    - label="other" 但置信度达标的输出保留为负样本类别，由界面按非目标手势显示。
    """

    def __init__(
        self,
        classifier: BaseClassifier,
        segmenter: Any | None = None,
        preprocessor: Any | None = None,
        confidence_threshold: float | None = None,
        cooldown_ms: int | None = None,
        queue_maxsize: int = 256,
        on_result: Callable[[Prediction], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        from algorithm.preprocessing import Preprocessor
        from algorithm.segmenter import Segmenter

        model_cfg = dict(load_model_config())
        # 优先复用真实分类器自身保存的 cfg（含训练时 mean/std 与 segmenter 参数），保证训练/在线预处理完全一致
        clf_cfg = getattr(classifier, "cfg", None)
        eff_cfg = clf_cfg if isinstance(clf_cfg, dict) else model_cfg
        self.classifier = classifier
        self.segmenter = segmenter if segmenter is not None else Segmenter(eff_cfg)
        if preprocessor is not None:
            self.preprocessor = preprocessor
        else:
            clf_pre = getattr(classifier, "preprocessor", None)
            self.preprocessor = clf_pre if clf_pre is not None else Preprocessor.from_model_config(eff_cfg)
        # TODO(TUNE/B,D): 用验证集 ROC/拒识曲线标定在线置信度阈值与输出冷却时长 | 输入: B 的真实验证集混淆矩阵/每类置信度分布与目标误触率 | 输出: configs/model_config.json 的 confidence_threshold 与 cooldown_ms | 验收: 在受试者独立测试集上统计误识别率与拒识率并达到小组约定指标（报告真实数值，不预设虚假指标）
        self.confidence_threshold = (
            float(confidence_threshold) if confidence_threshold is not None else float(model_cfg.get("confidence_threshold", 0.6))
        )
        self.cooldown_ms = int(cooldown_ms) if cooldown_ms is not None else int(model_cfg.get("cooldown_ms", 1500))
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(4, int(queue_maxsize)))
        self._on_result = on_result
        self._on_error = on_error
        self._listeners: list[Callable[[Prediction], None]] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._infer_lock = threading.Lock()
        self._last_emit_ms: int | None = None
        self.dropped_samples = 0
        self.suppressed_segments = 0
        self.emitted_count = 0
        self.last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def add_listener(self, callback: Callable[[Prediction], None]) -> None:
        self._listeners.append(callback)

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread = threading.Thread(target=self._run_loop, name="OnlineEngine", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        self._thread = None

    def feed_sample(self, sample: SensorSample) -> None:
        if self._stop_event.is_set() or self._thread is None:
            return
        try:
            self._queue.put_nowait(sample)
        except queue.Full:
            self.dropped_samples += 1

    def reset_cooldown(self) -> None:
        with self._infer_lock:
            self._last_emit_ms = None

    def process_segment(self, segment: Any) -> Prediction | None:
        """同步处理一个片段（后台线程内部调用，也供确定性单元测试直接调用）。"""
        with self._infer_lock:
            features = self.preprocessor.transform(segment)
            pred = self.classifier.predict(features)
            now_ms = int(time.monotonic() * 1000)
            if self._last_emit_ms is not None and now_ms - self._last_emit_ms < self.cooldown_ms:
                self.suppressed_segments += 1
                return None

            if pred.confidence < self.confidence_threshold or pred.label == REJECTED_LABEL:
                event = Prediction(
                    label=REJECTED_LABEL,
                    display_name=REJECTED_DISPLAY,
                    confidence=pred.confidence,
                    probs=pred.probs,
                    source=pred.source,
                    timestamp_ms=pred.timestamp_ms,
                )
            else:
                event = pred
            self._last_emit_ms = now_ms
            self.emitted_count += 1

        self._dispatch(event)
        return event

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None or self._stop_event.is_set():
                break
            try:
                segment = self.segmenter.push(item)
                if segment is not None:
                    self.process_segment(segment)
            except Exception as exc:
                self.last_error = str(exc)
                if self._on_error:
                    try:
                        self._on_error(str(exc))
                    except Exception:
                        pass

    def _dispatch(self, event: Prediction) -> None:
        callbacks = ([self._on_result] if self._on_result else []) + list(self._listeners)
        for cb in callbacks:
            try:
                cb(event)
            except Exception:
                pass
