import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from host.protocol_parser import ProtocolParser
from host.serial_transport import (
    TAG_BLUETOOTH,
    TAG_RECOMMENDED,
    classify_port_tag,
    recommend_daplink_ports,
)
from tools.list_serial_ports import build_port_rows, main as list_ports_main
from tools.raw_serial_capture import (
    check_output_path,
    capture,
    main as capture_main,
    normalize_suffix,
    summarize_capture,
)


def _mock_infos():
    return [
        {
            "device": "COM3",
            "description": "USB 串行设备 (COM3)",
            "hwid": r"USB VID_0D28&PID_0204&MI_01\7&131A901F&0&0001",
            "vid": 0x0D28,
            "pid": 0x0204,
            "serial_number": "07000001003500754B0000084E593433A5A5A5A597969908",
        },
        {
            "device": "COM5",
            "description": "蓝牙链接上的标准串行 (COM5)",
            "hwid": r"BTHENUM\{00001101-0000-1000-8000-00805F9B34FB}_VID&00010642_PID&0220\abc",
            "vid": None,
            "pid": None,
            "serial_number": "",
        },
        {
            "device": "COM6",
            "description": "蓝牙链接上的标准串行 (COM6)",
            "hwid": r"BTHENUM\{00001101-0000-1000-8000-00805F9B34FB}_LOCALMFG&0000\abc",
            "vid": None,
            "pid": None,
            "serial_number": "",
        },
        {
            "device": "COM8",
            "description": "USB-SERIAL CH340 (COM8)",
            "hwid": r"USB VID_1A86&PID_7523\123",
            "vid": 0x1A86,
            "pid": 0x7523,
            "serial_number": "",
        },
    ]


def test_port_classification_and_recommendation():
    infos = _mock_infos()
    tags = [classify_port_tag(i) for i in infos]
    assert tags == [TAG_RECOMMENDED, TAG_BLUETOOTH, TAG_BLUETOOTH, ""]
    rec = recommend_daplink_ports(infos)
    assert [r["device"] for r in rec] == ["COM3"]

    # pyserial 某些驱动下 p.vid/p.pid 为空但 hwid 带 VID/PID（支持两种常见 hwid 写法）
    info_no_vid = dict(infos[0], vid=None, pid=None)
    assert classify_port_tag(info_no_vid) == TAG_RECOMMENDED
    info_colon = dict(infos[0], vid=None, pid=None, hwid="USB VID:PID=0D28:0204 SER=xxx")
    assert classify_port_tag(info_colon) == TAG_RECOMMENDED

    rows = build_port_rows(infos)
    assert rows[0]["vid_hex"] == "0x0D28" and rows[0]["pid_hex"] == "0x0204"
    assert "蓝牙" in rows[1]["recommendation_note"]
    assert rows[0]["tag"] == TAG_RECOMMENDED


def test_list_serial_ports_cli_never_opens_port(monkeypatch, capsys):
    fake_ports = [
        SimpleNamespace(device="COM3", description="USB 串行设备 (COM3)", hwid="USB VID:PID=0D28:0204", vid=0x0D28, pid=0x0204, serial_number="SN1"),
        SimpleNamespace(device="COM5", description="蓝牙串口", hwid=r"BTHENUM\{...}", vid=None, pid=None, serial_number=None),
    ]
    fake_list_ports_mod = SimpleNamespace(comports=lambda: fake_ports)
    fake_serial_tools = SimpleNamespace(list_ports=fake_list_ports_mod)
    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=_forbidden_serial))
    monkeypatch.setitem(sys.modules, "serial.tools", fake_serial_tools)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", fake_list_ports_mod)

    rc = list_ports_main(["--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["recommended_ports"] == ["COM3"]
    assert payload["ports"][1]["tag"] == TAG_BLUETOOTH


def _forbidden_serial(*args, **kwargs):
    raise AssertionError("只读枚举脚本严禁打开串口")


class _FakeSerial:
    instances = []

    def __init__(self, port, baudrate, **kwargs):
        self.port = port
        self.baudrate = baudrate
        self.kwargs = dict(kwargs)
        self.dtr_states = []
        self.rts_states = []
        self.is_open = True
        self.writes = []
        self._chunks = list(self.scripted_chunks)
        _FakeSerial.instances.append(self)

    def setDTR(self, value):
        self.dtr_states.append(bool(value))

    def setRTS(self, value):
        self.rts_states.append(bool(value))

    def reset_input_buffer(self):
        pass

    scripted_chunks: list[bytes] = []

    def read(self, size):
        if self._chunks:
            return self._chunks.pop(0)
        return b""

    def write(self, data):
        self.writes.append(bytes(data))
        return len(data)

    def close(self):
        self.is_open = False


def _install_fake_serial(monkeypatch, chunks):
    _FakeSerial.instances = []
    _FakeSerial.scripted_chunks = list(chunks)
    fake_mod = types.ModuleType("serial")
    fake_mod.Serial = _FakeSerial
    fake_mod.EIGHTBITS = 8
    fake_mod.PARITY_NONE = "N"
    fake_mod.STOPBITS_ONE = 1
    monkeypatch.setitem(sys.modules, "serial", fake_mod)


def test_pyserial_transport_asserts_dtr_by_default(monkeypatch):
    import sys
    import types
    from host.serial_transport import PySerialTransport

    _install_fake_serial(monkeypatch, [b""])
    tr = PySerialTransport(port="COM3", baudrate=115200)
    tr.open()
    inst = _FakeSerial.instances[-1]
    assert inst.dtr_states == [True]
    assert inst.rts_states == []
    assert inst.kwargs["dsrdtr"] is False and inst.kwargs["rtscts"] is False and inst.kwargs["xonxoff"] is False
    assert tr.is_open
    tr.close()

    tr2 = PySerialTransport(port="COM3", baudrate=115200, dtr=False, rts=False)
    tr2.open()
    inst2 = _FakeSerial.instances[-1]
    assert inst2.dtr_states == [False] and inst2.rts_states == [False]
    tr2.close()


def test_raw_capture_passive_bin_exact_and_txt(monkeypatch, tmp_path):
    line1 = "加速度: -12008 3534 -9956 陀螺仪 -66 -4 0 温度 26.65\n"
    raw = ("正在采集\n" + line1).encode("gbk")
    # 模拟跨块切分（GBK 汉字中间切开 + 半行）
    chunks = [raw[:3], raw[3:7], raw[7:19], raw[19:]]
    _install_fake_serial(monkeypatch, chunks)
    prefix = tmp_path / "cap_passive"

    rc = capture_main(["--port", "COM3", "--baud", "921600", "--duration", "0.35", "--encoding", "gbk", "--out", str(prefix)])
    assert rc == 0
    bin_bytes = (tmp_path / "cap_passive.bin").read_bytes()
    assert bin_bytes == raw  # .bin 必须一字节不改
    assert _FakeSerial.instances[0].writes == []  # 未传 --send 时严禁发任何字节
    assert not _FakeSerial.instances[0].is_open  # 结束后串口已关闭

    txt = (tmp_path / "cap_passive.txt").read_text(encoding="utf-8")
    assert "HEX:" in txt and "解码文本(gbk, errors=replace):" in txt


def test_raw_capture_explicit_send_and_zero_byte_summary(monkeypatch, tmp_path, capsys):
    _install_fake_serial(monkeypatch, [b"\xff\x80\x01\nvalid\n"])
    prefix = tmp_path / "cap_send"
    capture(port="COM3", baud=115200, duration=0.7, encoding="utf-8", out=str(prefix), send="开始", send_encoding="gbk", send_suffix=r"\r\n", send_delay_s=0.05)
    assert _FakeSerial.instances[0].writes == ["开始\r\n".encode("gbk")]
    assert (tmp_path / "cap_send.bin").read_bytes() == b"\xff\x80\x01\nvalid\n"
    summary = summarize_capture(b"", "utf-8")
    assert "总字节数 = 0" in summary
    assert "串口已打开但 0 字节到达（这不代表波特率一定错，优先检查供电、接线、交叉 TX/RX 和目标板是否在发数据）" in summary
    out = capsys.readouterr().out
    assert "总字节数" in out


def test_raw_capture_refuses_msd_drive_and_suffix_parse(tmp_path):
    assert normalize_suffix("none") == b""
    assert normalize_suffix(r"\r\n") == b"\r\n"
    assert normalize_suffix(r"\n") == b"\n"
    with pytest.raises(ValueError, match="E:"):
        check_output_path(r"E:\test_capture")
    assert capture_main(["--port", "COM3", "--baud", "921600", "--duration", "1", "--out", r"E:\x"]) == 1


def test_parser_float_plus_anchored_and_garbage_bytes():
    p = ProtocolParser(encoding="utf-8", sample_pattern=r"^\s*加速度[:：]\s*([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+陀螺仪\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+温度\s+([-+]?\d+(?:\.\d+)?)\s*$", temp_input_mode="already_celsius")
    # 波特率不匹配产生的乱码字节（含非法 UTF-8）与正常数据混杂，跨多次 feed
    garbage1 = b"\xff\xfe\x80\xe5\xbc\n"
    valid1 = "加速度: +12.5 -3.25 100.0 陀螺仪 -1.5 2 3 温度 26.65\n".encode("utf-8")
    garbage2 = b"\xc3\x28\xa0\xa1\xff"
    valid2 = "日志前缀 加速度: 1 2 3 陀螺仪 4 5 6 温度 25.0 后缀\n".encode("utf-8")  # 非整行锚定，不应误判为样本
    status = "正在采集\n".encode("utf-8")

    stream = garbage1 + valid1[:13] + valid1[13:] + garbage2 + b"\n" + valid2 + status
    samples, statuses = [], []
    errors = []
    for i in range(0, len(stream), 5):  # 不按换行边界的小块切片
        res = p.feed(stream[i : i + 5])
        samples.extend(res.samples)
        statuses.extend(res.status_messages)
        errors.extend(res.errors)

    assert len(samples) == 1  # 只有 valid1 被识别
    assert samples[0].acc == (12.5, -3.25, 100.0)
    assert samples[0].temp == 26.65  # 严禁二次换算 raw/340+36.53
    assert statuses == ["正在采集"]
    assert p.total_decode_failures >= 1
    assert p.total_bad_bytes >= 1
    assert len(errors) >= 1

    # 默认 from_app_config 也必须 already_celsius 且只收整行
    p2 = ProtocolParser.from_app_config()
    r = p2.feed(b"bad \xff\xfe line\n" + "加速度: 1 2 3 陀螺仪 4 5 6 温度 30.1\n".encode("utf-8"))
    assert len(r.samples) == 1 and r.samples[0].temp == 30.1
    assert p2.total_bad_bytes > 0
