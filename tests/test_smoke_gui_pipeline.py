import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt5")
pytest.importorskip("pyqtgraph")
pytest.importorskip("serial")

from PyQt5.QtCore import QEventLoop, QTimer
from PyQt5.QtWidgets import QApplication

from host.app_controller import AppController
from host.ui.login_window import AuthService
from host.ui.main_window import MainWindow


def _pump_events(duration_ms: int, until=None) -> None:
    app = QApplication.instance() or QApplication([])
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(20)
    deadline = time.monotonic() + duration_ms / 1000.0

    def _check():
        if time.monotonic() >= deadline or (until is not None and until()):
            timer.stop()
            loop.quit()

    timer.timeout.connect(_check)
    timer.start()
    loop.exec_()


def test_auth_demo_account():
    auth = AuthService()
    assert auth.verify("admin", "123456") is True
    assert auth.verify("admin", "wrong") is False


class _FakeRealTransport:
    """测试用的假真实串口传输（替代 PySerialTransport，通过 monkeypatch 注入，不经模拟器模块）。"""

    last_instance = None

    def __init__(self, port, baudrate=115200, timeout_s=0.05, dtr=True, rts=None):
        self.port = port
        self.baudrate = baudrate
        self.timeout_s = timeout_s
        self.dtr = dtr
        self.rts = rts
        self._open = False
        self.writes = []
        self._counter = 0
        _FakeRealTransport.last_instance = self

    @property
    def is_open(self):
        return self._open

    def open(self):
        self._open = True

    def close(self):
        self._open = False

    def write(self, data):
        self.writes.append(bytes(data))
        return len(data)

    def read(self, size):
        if not self._open:
            return b""
        time.sleep(0.01)
        self._counter += 1
        line = f"Acel: {self._counter * 20} -7000 -14000    Gyro: -76 2 -26\n"
        return line.encode("ascii")


def test_main_window_real_serial_pipeline_end_to_end(monkeypatch):
    monkeypatch.setattr("host.app_controller.PySerialTransport", _FakeRealTransport)
    monkeypatch.setattr("host.ui.main_window.list_serial_port_infos", lambda: [
        {"device": "COM3", "description": "USB 串行设备 (COM3)", "hwid": "USB VID:PID=0D28:0204", "vid": 0x0D28, "pid": 0x0204, "serial_number": ""}
    ])

    app = QApplication.instance() or QApplication([])
    controller = AppController()
    window = MainWindow(controller=controller)
    try:
        # 1. 界面已移除“内置模拟器 / 传输模式”选择，只保留真实串口
        assert not hasattr(window, "mode_combo")
        assert window.port_combo.currentText() == "COM3"
        # 硬件控制与数据集采集两个功能区已按需求从界面移除
        for removed_attr in (
            "start_acq_btn", "stop_acq_btn", "calibrate_btn", "window_spin",
            "start_rec_btn", "stop_rec_btn", "gesture_combo", "subject_edit", "record_path_label",
        ):
            assert not hasattr(window, removed_attr)

        # 2. 打开真实串口 -> 自动发送开始命令并读字节 -> 解析 -> 曲线与串口卡片数据状态更新
        window.open_btn.click()
        assert controller.is_connected
        _pump_events(2000, until=lambda: controller.total_samples >= 30)
        assert controller.total_samples >= 20
        assert controller.parse_errors == 0
        t_arr, values = controller.get_plot_snapshot()
        assert values.shape[0] == 6 and values.shape[1] >= 20 and len(t_arr) == values.shape[1]
        assert str(controller.total_samples) in window.link_stats_label.text()
        start_b = "开始\n".encode("utf-8")
        stop_b = "结束\n".encode("utf-8")
        assert _FakeRealTransport.last_instance.writes == [start_b]

        # 2b. 已移除硬件控制按钮：打开串口连接后自动启动本地实时识别，且可用结果面板里的勾选框启停
        assert controller.is_acquiring
        assert window.realtime_check.isChecked()
        window.realtime_check.setChecked(False)
        assert not controller.is_acquiring
        assert not window.realtime_check.isChecked()
        window.realtime_check.setChecked(True)
        assert controller.is_acquiring
        assert _FakeRealTransport.last_instance.writes == [start_b, stop_b, start_b]

        # 3. 暂停显示与清空曲线按钮响应正常
        window.pause_plot_btn.click()
        assert window.pause_plot_btn.text() == "恢复刷新显示"
        window.pause_plot_btn.click()
        assert window.pause_plot_btn.text() == "暂停刷新显示"
        window.clear_plot_btn.click()
        assert len(controller.get_plot_snapshot()[0]) == 0

        # 4. 未选择 CSV 时点击识别给出明确提示
        window.recognize_file_btn.click()
        assert "请先" in window.offline_result_label.text()
    finally:
        window.close()
        app.processEvents()

    assert not controller.is_connected
    assert controller.worker is None
