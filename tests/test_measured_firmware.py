import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from common.types import SensorSample
from host.protocol_parser import MEASURED_ACEL_GYRO_PATTERN, ProtocolParser

REAL_LINES = [
    "Acel:       6   -7068  -14026    Gyro:     -76       2     -26\n",
    "Acel:      22   -7062  -14016    Gyro:     -76       3     -27\n",
    "Acel:      32   -7054  -14034    Gyro:     -76       3     -26\n",
]


def test_measured_acel_gyro_lines_and_temp_none():
    parser = ProtocolParser.from_app_config(sample_period_ms=106)
    raw = ("".join(REAL_LINES)).encode("ascii")
    samples = []
    errors = []
    # 模拟不规则网络/串口切片
    for pos in range(0, len(raw), 17):
        res = parser.feed(raw[pos : pos + 17])
        samples.extend(res.samples)
        errors.extend(res.errors)
    assert errors == []
    assert len(samples) == 3
    assert samples[0].acc == (6.0, -7068.0, -14026.0)
    assert samples[0].gyro == (-76.0, 2.0, -26.0)
    assert samples[0].temp is None

    batch_parser = ProtocolParser.from_app_config(sample_period_ms=106)
    bres = batch_parser.feed("".join(REAL_LINES).encode("ascii"))
    assert [s.t_ms for s in bres.samples] == [bres.samples[0].t_ms, bres.samples[0].t_ms + 106, bres.samples[0].t_ms + 212]

    # 同时兼容课件中文行
    r2 = parser.feed("加速度: -12008 3534 -9956 陀螺仪 -66 -4 0 温度 26.65\n".encode("utf-8"))
    assert len(r2.samples) == 1 and r2.samples[0].temp == 26.65 and r2.errors == []


def test_measured_regex_rejects_trailing_junk():
    import re

    rx = re.compile(MEASURED_ACEL_GYRO_PATTERN)
    assert rx.fullmatch(REAL_LINES[0].strip()) is not None
    assert rx.fullmatch(REAL_LINES[0].strip() + " 温度 26") is None


@pytest.mark.skipif(pytest.importorskip("PyQt5") is None, reason="PyQt5 missing")
def test_app_controller_real_serial_passive_zero_writes(monkeypatch):
    from PyQt5.QtCore import QCoreApplication, QEventLoop, QTimer

    from host.app_controller import AppController

    class _PassiveSerialFake:
        def __init__(self, port, baudrate=115200, timeout_s=0.05):
            self.port = port
            self.baudrate = baudrate
            self._open = False
            self.writes = []
            self._payload = ("".join(REAL_LINES) * 20).encode("ascii")
            self._pos = 0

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
            if self._pos >= len(self._payload):
                time.sleep(0.02)
                return b""
            chunk = self._payload[self._pos : self._pos + 63]
            self._pos += len(chunk)
            time.sleep(0.005)
            return chunk

    monkeypatch.setattr("host.app_controller.PySerialTransport", _PassiveSerialFake)
    app = QCoreApplication.instance() or QCoreApplication([])
    controller = AppController()
    try:
        assert controller.open_connection(port="COM3", baudrate=115200)
        assert controller.start_acquisition()
        assert controller.is_acquiring

        loop = QEventLoop()
        QTimer.singleShot(250, loop.quit)
        loop.exec_()

        assert controller.total_samples >= 5, f"被动接收未解析到样本: {controller.total_samples}"
        assert controller.parse_errors == 0
        transport = controller.transport
        assert transport.writes == [], f"被动模式严禁往真实串口写任何字节，实际写了: {transport.writes}"

        assert not controller.send_calibrate()
        assert controller.stop_acquisition()
        assert not controller.is_acquiring
        assert transport.writes == []
    finally:
        controller.shutdown()
        app.processEvents()
