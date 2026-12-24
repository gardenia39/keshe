from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QObject, pyqtSignal

from common.config import CONFIG_DIR, load_app_config, load_classes, load_json
from common.types import Prediction, SensorSample
from host.protocol_parser import (
    ProtocolParser,
    build_calibrate_command,
    build_start_command,
    build_stop_command,
)
from host.serial_transport import BaseTransport, PySerialTransport
from host.serial_worker import SerialWorker
from runtime.classifier import BaseClassifier, MockClassifier, TorchCNNClassifier
from runtime.online_engine import REJECTED_LABEL, OnlineEngine
from runtime.recorder import DataRecorder

ACTIVE_MODEL_CONFIG_FILE = CONFIG_DIR / "model_config.json"


class AppController(QObject):
    """组合根：连接 传输层 -> SerialWorker -> ProtocolParser -> (Recorder + 曲线缓冲 + OnlineEngine)。"""

    samples_batch_received = pyqtSignal(object)  # list[SensorSample]
    prediction_ready = pyqtSignal(object)  # Prediction（工作线程通过 Qt 队列信号回到主线程）
    status_message = pyqtSignal(str)
    connection_changed = pyqtSignal(bool, str)
    acquisition_changed = pyqtSignal(bool)
    recording_changed = pyqtSignal(bool, str)
    parse_stats_changed = pyqtSignal(int, int, int, float)  # 样本总数, 解析错误数, 队列丢弃数, 估算Hz
    offline_result = pyqtSignal(object, str)  # Prediction|None, 提示文本
    raw_bytes_received = pyqtSignal(bytes)  # 未解析前的原始串口字节（供原始监视区使用）
    classifier_changed = pyqtSignal(bool, str)  # 当前是否为真实模型分类器、说明信息

    def __init__(
        self,
        classifier: BaseClassifier | None = None,
        app_config: dict[str, Any] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.app_config = app_config or load_app_config()
        self.classifier: BaseClassifier = classifier if classifier is not None else MockClassifier()
        self.transport: BaseTransport | None = None
        self.worker: SerialWorker | None = None
        self.parser: ProtocolParser | None = None
        self.online_engine: OnlineEngine | None = None
        self.recorder: DataRecorder | None = None

        self.encoding = self.app_config["protocol"].get("encoding", "utf-8")
        self._connected = False
        self._acquiring = False
        self._shutdown_done = False
        self._plot_lock = threading.Lock()
        max_points = int(self.app_config.get("ui", {}).get("plot_max_points", 20000))
        self._plot_t: deque[int] = deque(maxlen=max_points)
        self._plot_ch: list[deque[float]] = [deque(maxlen=max_points) for _ in range(6)]
        self._rate_t: deque[int] = deque(maxlen=200)
        self._total_samples = 0
        self._total_bytes_received = 0
        self._connected_at_monotonic = 0.0
        self._last_t_ms: int | None = None
        self.last_offline_message = ""
        self.last_model_message = "未加载真实模型：当前为占位分类器（输出仅用于界面联调，非模型识别结果）"
        self._last_record_csv = ""

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_acquiring(self) -> bool:
        return self._acquiring

    @property
    def is_recording(self) -> bool:
        return bool(self.recorder and self.recorder.is_recording)

    @property
    def total_samples(self) -> int:
        return self._total_samples

    @property
    def parse_errors(self) -> int:
        return self.parser.total_errors if self.parser else 0

    @property
    def total_bytes_received(self) -> int:
        return self._total_bytes_received

    @property
    def connected_elapsed_s(self) -> float:
        if not self._connected or self._connected_at_monotonic <= 0:
            return 0.0
        return time.monotonic() - self._connected_at_monotonic

    def command_encoding(self) -> str:
        return self.app_config["protocol"].get("command_encoding") or self.encoding

    @property
    def is_mock_classifier(self) -> bool:
        return isinstance(self.classifier, MockClassifier)

    def mode_badge(self) -> tuple[bool, str]:
        if self.is_mock_classifier:
            if self._connected:
                return True, "数据：真实串口实时数据 ｜ 模型：未加载真实权重（当前为占位分类器，结果非模型识别）"
            return True, "数据：未连接真实串口 ｜ 模型：未加载真实权重（当前为占位分类器，结果非模型识别）"
        if not self._connected:
            return True, "数据：尚未连接真实串口 ｜ 模型：已加载真实模型（TorchCNN）"
        return False, "数据：真实串口实时数据 ｜ 模型：真实模型（TorchCNN）"

    def set_classifier(self, classifier: BaseClassifier) -> None:
        was_acquiring = self._acquiring
        if was_acquiring:
            self.stop_acquisition()
        self.classifier = classifier
        if self.online_engine is not None:
            self.online_engine.stop()
        self.online_engine = None
        self.classifier_changed.emit(not self.is_mock_classifier, self.last_model_message)
        if was_acquiring:
            self.start_acquisition()

    def open_connection(
        self,
        port: str | None = None,
        baudrate: int | None = None,
        encoding: str | None = None,
    ) -> bool:
        if self._connected and self.transport is not None and self.transport.is_open:
            self.status_message.emit("连接已打开；如需切换串口或波特率请先关闭连接")
            return True

        proto_cfg = self.app_config["protocol"]
        serial_cfg = self.app_config["serial"]
        self.encoding = encoding or proto_cfg.get("encoding", "utf-8")

        if not port:
            self.status_message.emit("未指定串口号：请点击“刷新串口”选择真实 COM 口（默认预选 DAPLink）")
            return False
        br = int(baudrate or serial_cfg.get("baudrate", 115200))
        transport: BaseTransport = PySerialTransport(
            port=port, baudrate=br, timeout_s=float(serial_cfg.get("timeout_s", 0.05))
        )
        desc = f"真实串口 {port} @ {br}（8N1）"

        try:
            transport.open()
        except Exception as exc:
            self.status_message.emit(f"打开串口失败: {exc}")
            return False

        self.transport = transport
        real_period_ms = int(proto_cfg.get("nominal_sample_period_ms", 106))
        self.parser = ProtocolParser.from_app_config(
            self.app_config,
            encoding=self.encoding,
            sample_period_ms=real_period_ms,
        )
        self._total_samples = 0
        self._total_bytes_received = 0
        self._connected_at_monotonic = time.monotonic()
        self._last_t_ms = None
        with self._plot_lock:
            self._plot_t.clear()
            self._rate_t.clear()
            for ch in self._plot_ch:
                ch.clear()

        worker = SerialWorker(transport, parent=self)
        worker.bytes_received.connect(self._on_bytes)
        worker.worker_error.connect(self._on_worker_error)
        worker.start()
        self.worker = worker
        self._connected = True
        self.connection_changed.emit(True, desc)
        self.status_message.emit(f"已连接：{desc}")
        self.parse_stats_changed.emit(0, 0, 0, 0.0)
        return True

    def close_connection(self) -> None:
        self.stop_acquisition()
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.stop()
            worker.wait(2500)
            if worker.isRunning():
                self.status_message.emit("警告：串口读取线程未在 2.5 秒内退出")
            worker.deleteLater()
        if self.transport is not None:
            try:
                self.transport.close()
            except Exception as exc:
                self.status_message.emit(f"关闭传输异常: {exc}")
            self.transport = None
        self._connected = False
        self.connection_changed.emit(False, "未连接")
        self.status_message.emit("连接已关闭")

    def _auto_send_commands(self) -> bool:
        return bool(self.app_config["protocol"].get("real_serial_auto_send_commands", False))

    def start_acquisition(self) -> bool:
        if not self._connected or self.transport is None or not self.transport.is_open:
            self.status_message.emit("请先点击“打开连接”打开真实串口")
            return False
        self._ensure_engine()
        assert self.online_engine is not None
        self.online_engine.reset_cooldown()
        self.online_engine.start()
        send_cmd = self._auto_send_commands()
        if send_cmd:
            try:
                line_ending = self.app_config["protocol"].get("line_ending", "\n")
                self.transport.write(build_start_command(encoding=self.command_encoding(), line_ending=line_ending))
            except Exception as exc:
                self.status_message.emit(f"发送开始命令失败: {exc}")
                self.online_engine.stop()
                return False
        self._acquiring = True
        self.acquisition_changed.emit(True)
        if send_cmd:
            self.status_message.emit("已开始采集")
        else:
            self.status_message.emit("已开始本地采集与识别（真实固件被动接收模式：上电自发数据，未向串口发送命令字节）")
        return True

    def stop_acquisition(self) -> bool:
        was_acquiring = self._acquiring
        send_cmd = self._auto_send_commands()
        if self.transport is not None and self.transport.is_open and was_acquiring and send_cmd:
            try:
                line_ending = self.app_config["protocol"].get("line_ending", "\n")
                self.transport.write(build_stop_command(encoding=self.command_encoding(), line_ending=line_ending))
            except Exception as exc:
                self.status_message.emit(f"发送停止命令失败: {exc}")
        self._acquiring = False
        if self.online_engine is not None:
            self.online_engine.stop(timeout_s=2.0)
        if was_acquiring:
            self.acquisition_changed.emit(False)
            if send_cmd:
                self.status_message.emit("已停止采集（连接保持打开，可再次开始）")
            else:
                self.status_message.emit("已停止本地采集与识别（被动模式未发送停止字节，目标板若自发输出将继续仅更新曲线）")
        return True

    def send_calibrate(self) -> bool:
        if not self._connected or self.transport is None or not self.transport.is_open:
            self.status_message.emit("未连接，无法发送零偏校准命令")
            return False
        if not self._auto_send_commands():
            self.status_message.emit("已拦截校准发送：当前为被动接收模式（real_serial_auto_send_commands=false），未向串口发送任何字节")
            return False
        try:
            line_ending = self.app_config["protocol"].get("line_ending", "\n")
            self.transport.write(build_calibrate_command(encoding=self.command_encoding(), line_ending=line_ending))
            self.status_message.emit("已发送零偏校准命令（请观察设备状态回复）")
            return True
        except Exception as exc:
            self.status_message.emit(f"发送校准命令失败: {exc}")
            return False

    def start_recording(self, meta: dict[str, Any]) -> str:
        if self.recorder is None:
            self.recorder = DataRecorder()
        path = self.recorder.start(meta)
        self._last_record_csv = str(path)
        self.recording_changed.emit(True, str(path))
        self.status_message.emit(f"开始记录原始数据 -> {path}")
        return str(path)

    def stop_recording(self) -> str:
        path = ""
        if self.recorder is not None:
            saved = self.recorder.stop()
            path = str(saved or self._last_record_csv)
        self.recording_changed.emit(False, path)
        if path:
            self.status_message.emit(f"已停止记录并保存: {path}")
        return path

    def recognize_file(self, path: str) -> Prediction | None:
        csv_path = Path(path)
        if self.is_mock_classifier or isinstance(self.classifier, MockClassifier):
            msg = (
                "尚未加载真实模型权重：当前为占位分类器，离线识别不会输出伪造结果。"
                "请先采集真实数据训练模型，再点击“加载/刷新真实模型”。"
            )
            self.last_offline_message = msg
            self.status_message.emit(msg)
            self.offline_result.emit(None, msg)
            return None

        try:
            from algorithm.dataset import load_csv_segment, make_sensor_samples, segment_file_samples

            arr, t_list = load_csv_segment(csv_path)
            samples = make_sensor_samples(arr, t_list)
            if len(samples) < 4:
                raise ValueError(f"文件有效样本过少（{len(samples)} 行）")

            clf_cfg = getattr(self.classifier, "cfg", None) or {}
            segs, _mode = segment_file_samples(samples, clf_cfg, {"fallback_whole_trial": True})
            preproc = getattr(self.classifier, "preprocessor", None) or self._get_preprocessor()

            prob_sum: dict[str, float] = {}
            seg_summary: list[str] = []
            n_used = 0
            for seg in segs:
                pred_seg = self.classifier.predict(preproc.transform(seg))
                for k, v in pred_seg.probs.items():
                    prob_sum[k] = prob_sum.get(k, 0.0) + float(v)
                seg_summary.append(f"{pred_seg.display_name}({pred_seg.confidence:.0%})")
                n_used += 1

            if n_used == 0:
                raise ValueError("分段结果为空")
            probs = {k: v / n_used for k, v in prob_sum.items()}
            best_label = max(probs, key=lambda k: probs[k])
            registry = getattr(self.classifier, "classes", None) or load_classes()
            last_ts = int(samples[-1].t_ms)
            agg = Prediction(
                label=best_label,
                display_name=registry.display_name_for(best_label),
                confidence=float(probs[best_label]),
                probs=probs,
                source="pc",
                timestamp_ms=last_ts,
            )
            seg_detail = "、".join(seg_summary[:6]) + ("..." if len(seg_summary) > 6 else "")
            msg = (
                f"离线文件识别完成：{agg.display_name}（聚合置信度 {agg.confidence:.1%}，来源：真实模型，"
                f"共 {n_used} 个分段投票：{seg_detail}）"
            )
            self.last_offline_message = msg
            self.status_message.emit(msg)
            self.offline_result.emit(agg, msg)
            return agg
        except Exception as exc:
            msg = f"离线文件识别失败: {exc}"
            self.last_offline_message = msg
            self.status_message.emit(msg)
            self.offline_result.emit(None, msg)
            return None

    def load_real_model(
        self, weights_path: str | Path | None = None, model_config: dict | None = None
    ) -> bool:
        try:
            if model_config is None:
                cfg_file = Path(ACTIVE_MODEL_CONFIG_FILE)
                if cfg_file.is_file():
                    model_config = load_json(cfg_file)
            clf = TorchCNNClassifier(model_config=model_config, weights_path=weights_path)
        except Exception as exc:
            self.last_model_message = f"真实模型未加载成功（保持当前识别器不变）: {exc}"
            self.status_message.emit(self.last_model_message)
            self.classifier_changed.emit(not self.is_mock_classifier, self.last_model_message)
            return False

        self.last_model_message = (
            f"已加载真实模型（版本 {clf.cfg.get('model_version', '?')}），权重文件: {clf.weights_path.name}"
        )
        self.set_classifier(clf)
        self.status_message.emit(self.last_model_message)
        return True

    def auto_load_real_model(self) -> bool:
        """启动时若存在训练导出的活动配置 configs/model_config.json 则尝试自动加载，否则保持未加载真实模型状态。"""
        cfg_file = Path(ACTIVE_MODEL_CONFIG_FILE)
        if not cfg_file.is_file():
            self.last_model_message = (
                "未找到训练导出的 configs/model_config.json，尚未加载真实模型（当前为占位分类器，输出非模型识别结果）"
            )
            return False
        return self.load_real_model()

    def clear_plot_buffer(self) -> None:
        """清空曲线显示缓冲（不影响累计样本计数、数据记录或在线识别队列）。"""
        with self._plot_lock:
            self._plot_t.clear()
            for ch in self._plot_ch:
                ch.clear()

    def get_plot_snapshot(self) -> tuple[Any, Any]:
        import numpy as np

        with self._plot_lock:
            t = np.asarray(self._plot_t, dtype=np.float64)
            vals = np.vstack([np.asarray(ch, dtype=np.float64) for ch in self._plot_ch]) if self._plot_t else np.zeros((6, 0))
        return t, vals

    def estimate_sample_rate(self) -> float:
        with self._plot_lock:
            if len(self._rate_t) < 10:
                return 0.0
            span = self._rate_t[-1] - self._rate_t[0]
            return float((len(self._rate_t) - 1) * 1000.0 / span) if span > 0 else 0.0

    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        # 退出顺序：停止记录 → 停止采集/引擎 → 停止并等待读取线程 → 关闭串口
        try:
            self.stop_recording()
        except Exception:
            pass
        try:
            self.stop_acquisition()
        except Exception:
            pass
        self.close_connection()
        if self.online_engine is not None:
            self.online_engine.stop(timeout_s=1.0)

    def _ensure_engine(self) -> None:
        online_cfg = self.app_config.get("online", {})
        if self.online_engine is None:
            self.online_engine = OnlineEngine(
                classifier=self.classifier,
                confidence_threshold=float(online_cfg.get("confidence_threshold", 0.6)),
                cooldown_ms=int(online_cfg.get("cooldown_ms", 1500)),
                queue_maxsize=int(online_cfg.get("queue_maxsize", 256)),
                on_result=self.prediction_ready.emit,
                on_error=lambda msg: self.status_message.emit(f"在线推理异常: {msg}"),
            )

    def _get_preprocessor(self):
        from algorithm.preprocessing import Preprocessor

        return Preprocessor()

    def _on_bytes(self, data: bytes) -> None:
        if self._shutdown_done or self.parser is None:
            return
        self._total_bytes_received += len(data)
        self.raw_bytes_received.emit(bytes(data))
        res = self.parser.feed(data)
        for msg in res.status_messages:
            self.status_message.emit(msg)
        if res.errors:
            self.status_message.emit(f"本批解析错误 {len(res.errors)} 条（累计 {self.parser.total_errors}），示例: {res.errors[0][:80]}")

        samples = res.samples
        if samples:
            with self._plot_lock:
                for s in samples:
                    self._plot_t.append(s.t_ms)
                    self._rate_t.append(s.t_ms)
                    vec = s.as_six_vector()
                    for i in range(6):
                        self._plot_ch[i].append(vec[i])
            self._total_samples += len(samples)
            self._last_t_ms = samples[-1].t_ms
            if self._acquiring and self.online_engine is not None:
                for s in samples:
                    self.online_engine.feed_sample(s)
            if self.recorder is not None and self.recorder.is_recording:
                for s in samples:
                    self.recorder.write_sample(s)
            self.samples_batch_received.emit(list(samples))

        self.parse_stats_changed.emit(
            self._total_samples,
            self.parse_errors,
            self.online_engine.dropped_samples if self.online_engine else 0,
            self.estimate_sample_rate(),
        )

    def _on_worker_error(self, message: str) -> None:
        self.status_message.emit(message)
