from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from common.errors import TransportError


class BaseTransport(ABC):
    @property
    @abstractmethod
    def is_open(self) -> bool: ...

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def write(self, data: bytes) -> int: ...

    @abstractmethod
    def read(self, size: int) -> bytes: ...


class PySerialTransport(BaseTransport):
    """基于 pyserial 的真实串口；默认拉高 DTR 触发 DAPLink CDC 数据转发（与串口助手默认行为一致）。"""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout_s: float = 0.05,
        dtr: bool = True,
        rts: bool | None = None,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_s = float(timeout_s)
        self.dtr = bool(dtr)
        self.rts = None if rts is None else bool(rts)
        self._serial: Any = None

    @property
    def is_open(self) -> bool:
        return bool(self._serial is not None and self._serial.is_open)

    def open(self) -> None:
        if self.is_open:
            return
        try:
            import serial
        except ImportError as exc:
            raise TransportError("未安装 pyserial，无法打开真实串口；请安装 requirements-core.txt") from exc
        try:
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self.timeout_s,
                write_timeout=1.0,
                dsrdtr=False,
                rtscts=False,
                xonxoff=False,
            )
            if self.rts is not None:
                self._serial.setRTS(self.rts)
            self._serial.setDTR(self.dtr)
            self._serial.reset_input_buffer()
        except Exception as exc:
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:
                    pass
            self._serial = None
            raise TransportError(
                f"打开串口失败 ({self.port} @ {self.baudrate}): {exc}（若端口被 UartAssist 等工具占用请先关闭）"
            ) from exc

    def close(self) -> None:
        if self._serial is not None:
            try:
                if self._serial.is_open:
                    self._serial.close()
            finally:
                self._serial = None

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise TransportError("串口未打开，无法写入命令")
        try:
            return int(self._serial.write(data))
        except Exception as exc:
            raise TransportError(f"串口写入失败: {exc}") from exc

    def read(self, size: int) -> bytes:
        if not self.is_open:
            return b""
        try:
            return bytes(self._serial.read(size))
        except Exception as exc:
            raise TransportError(f"串口读取失败: {exc}") from exc


DEFAULT_DAPLINK_VID = 0x0D28
DEFAULT_DAPLINK_PID = 0x0204

TAG_RECOMMENDED = "RECOMMENDED_DAPLINK"
TAG_BLUETOOTH = "BLUETOOTH_IGNORE"


def list_serial_ports() -> list[str]:
    return sorted(info["device"] for info in list_serial_port_infos())


def list_serial_port_infos() -> list[dict[str, Any]]:
    """只读枚举系统串口，绝不 open 任何端口。字段供 UI 与 tools/list_serial_ports.py 共用。"""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    infos: list[dict[str, Any]] = []
    for p in list_ports.comports():
        vid = int(p.vid) if p.vid is not None else None
        pid = int(p.pid) if p.pid is not None else None
        infos.append(
            {
                "device": str(p.device or ""),
                "description": str(p.description or ""),
                "hwid": str(p.hwid or ""),
                "vid": vid,
                "pid": pid,
                "serial_number": str(p.serial_number) if p.serial_number else "",
            }
        )
    infos.sort(key=lambda item: item["device"])
    return infos


def is_bluetooth_port(info: dict[str, Any]) -> bool:
    hwid = str(info.get("hwid") or "").upper()
    instance_id = str(info.get("instance_id") or "").upper()
    return "BTHENUM" in hwid or "BTHENUM" in instance_id or "BLUETOOTH" in str(info.get("description") or "").upper()


def is_daplink_port(info: dict[str, Any], vid: int = DEFAULT_DAPLINK_VID, pid: int = DEFAULT_DAPLINK_PID) -> bool:
    if is_bluetooth_port(info):
        return False
    p_vid = info.get("vid")
    p_pid = info.get("pid")
    if p_vid is not None and p_pid is not None:
        try:
            return int(p_vid) == int(vid) and int(p_pid) == int(pid)
        except (TypeError, ValueError):
            pass
    # 部分系统 p.vid/p.pid 为空时退化为匹配 hwid（兼容 VID_0D28&PID_0204 与 VID:PID=0D28:0204 两种格式）
    hwid = str(info.get("hwid") or "").upper()
    vs, ps = f"{int(vid):04X}", f"{int(pid):04X}"
    return (f"VID_{vs}" in hwid and f"PID_{ps}" in hwid) or (f"{vs}:{ps}" in hwid)


def classify_port_tag(info: dict[str, Any], vid: int = DEFAULT_DAPLINK_VID, pid: int = DEFAULT_DAPLINK_PID) -> str:
    if is_daplink_port(info, vid=vid, pid=pid):
        return TAG_RECOMMENDED
    if is_bluetooth_port(info):
        return TAG_BLUETOOTH
    return ""


def recommend_daplink_ports(
    infos: list[dict[str, Any]], vid: int = DEFAULT_DAPLINK_VID, pid: int = DEFAULT_DAPLINK_PID
) -> list[dict[str, Any]]:
    return [item for item in infos if is_daplink_port(item, vid=vid, pid=pid)]
