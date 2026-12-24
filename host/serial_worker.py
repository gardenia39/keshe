from __future__ import annotations

import threading

from PyQt5.QtCore import QThread, pyqtSignal

from host.serial_transport import BaseTransport


class SerialWorker(QThread):
    """在后台 QThread 中循环读字节；只通过 pyqtSignal 输出，绝不直接操作 UI 控件。"""

    bytes_received = pyqtSignal(bytes)
    worker_error = pyqtSignal(str)

    def __init__(self, transport: BaseTransport, parent=None) -> None:
        super().__init__(parent)
        self._transport = transport
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                data = self._transport.read(4096)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.worker_error.emit(f"读取线程异常退出: {exc}")
                break
            if self._stop_event.is_set():
                break
            if data:
                self.bytes_received.emit(bytes(data))
