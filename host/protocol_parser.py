from __future__ import annotations

import re
import time
from collections import deque

from common.config import load_app_config
from common.types import ParseResult, SensorSample

# TODO(CONFIRM/A,C): 确认实物固件数据行的准确正则、中文命令文本与 UTF-8/GBK 编码 | 输入: 串口助手保存的原始日志(含HEX)与固件源码 | 输出: configs/app_config.json 的 protocol 段及 protocol_parser.py 默认正则/命令 | 验收: 实物连续采集1000行，状态行不误判为样本，误解析和丢行有统计且符合要求

DEFAULT_SAMPLE_PATTERN = (
    r"^\s*加速度[:：]\s*([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+"
    r"陀螺仪\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+"
    r"温度\s+([-+]?\d+(?:\.\d+)?)\s*$"
)
MEASURED_ACEL_GYRO_PATTERN = (
    r"^\s*Acel:\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+"
    r"Gyro:\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s*$"
)
DEFAULT_STATUS_PREFIXES = ("正在采集", "结束采集", "校准", "模拟器", "就绪", "STAT", "OK")


def build_start_command(
    encoding: str | None = None, line_ending: str | None = None, command: str | None = None
) -> bytes:
    cfg = load_app_config()["protocol"]
    text = command if command is not None else cfg["start_command"]
    enc = encoding or cfg.get("command_encoding") or cfg.get("encoding", "utf-8")
    le = line_ending if line_ending is not None else cfg.get("line_ending", "\n")
    return (text + le).encode(enc)


def build_stop_command(
    encoding: str | None = None, line_ending: str | None = None, command: str | None = None
) -> bytes:
    cfg = load_app_config()["protocol"]
    text = command if command is not None else cfg["stop_command"]
    enc = encoding or cfg.get("command_encoding") or cfg.get("encoding", "utf-8")
    le = line_ending if line_ending is not None else cfg.get("line_ending", "\n")
    return (text + le).encode(enc)


def build_calibrate_command(
    encoding: str | None = None, line_ending: str | None = None, command: str | None = None
) -> bytes:
    cfg = load_app_config()["protocol"]
    text = command if command is not None else cfg["calibrate_command"]
    enc = encoding or cfg.get("command_encoding") or cfg.get("encoding", "utf-8")
    le = line_ending if line_ending is not None else cfg.get("line_ending", "\n")
    return (text + le).encode(enc)


class ProtocolParser:
    """增量字节缓冲解析器：按 \n 切整行、去 \r，半行跨包不提前解码。"""

    def __init__(
        self,
        encoding: str = "utf-8",
        sample_pattern: str = DEFAULT_SAMPLE_PATTERN,
        max_line_bytes: int = 512,
        error_history_limit: int = 100,
        status_prefixes: tuple[str, ...] = DEFAULT_STATUS_PREFIXES,
        sample_period_ms: int = 10,
        temp_input_mode: str = "already_celsius",
        extra_sample_patterns: list[str] | None = None,
    ) -> None:
        if max_line_bytes < 32:
            raise ValueError("max_line_bytes 过小（至少 32）")
        self.encoding = encoding
        self._regex = re.compile(sample_pattern)
        self._extra_regexes = [re.compile(p) for p in (extra_sample_patterns or [])]
        self.max_line_bytes = int(max_line_bytes)
        self._status_prefixes = tuple(status_prefixes)
        self._sample_period_ms = max(1, int(sample_period_ms))
        self.temp_input_mode = temp_input_mode
        self._buffer = bytearray()
        self._discarding_long_line = False
        self.recent_errors: deque[str] = deque(maxlen=error_history_limit)
        self.total_samples = 0
        self.total_errors = 0
        self.total_status = 0
        self.total_bad_bytes = 0
        self.total_decode_failures = 0
        self._last_t_ms = 0

    @classmethod
    def from_app_config(
        cls, cfg: dict | None = None, encoding: str | None = None, sample_period_ms: int | None = None
    ) -> "ProtocolParser":
        app_cfg = cfg or load_app_config()
        p = app_cfg["protocol"]
        period_ms = sample_period_ms or p.get("nominal_sample_period_ms") or 106
        return cls(
            encoding=encoding or p.get("encoding", "utf-8"),
            sample_pattern=p.get("sample_regex", DEFAULT_SAMPLE_PATTERN),
            max_line_bytes=int(p.get("max_line_bytes", 512)),
            error_history_limit=int(p.get("error_history_limit", 100)),
            sample_period_ms=int(period_ms),
            temp_input_mode=p.get("temp_input_mode", "already_celsius"),
            extra_sample_patterns=p.get("extra_sample_patterns"),
        )

    def feed(self, data: bytes) -> ParseResult:
        result = ParseResult()
        if not data:
            return result
        self._buffer.extend(data)

        raw_lines: list[bytes] = []
        while True:
            nl = self._buffer.find(b"\n")
            if nl < 0:
                if len(self._buffer) > self.max_line_bytes:
                    if not self._discarding_long_line:
                        self._record_error(result, f"超长行（>{self.max_line_bytes} 字节且无换行），丢弃并等待下一换行")
                        self._discarding_long_line = True
                    # 仅保留尾部有限字节，防止缓冲区无限增长
                    keep = min(len(self._buffer), self.max_line_bytes // 2)
                    del self._buffer[: len(self._buffer) - keep]
                break
            line = bytes(self._buffer[:nl])
            del self._buffer[: nl + 1]
            if self._discarding_long_line:
                self._discarding_long_line = False
                continue
            if line.endswith(b"\r"):
                line = line[:-1]
            raw_lines.append(line)

        parsed_rows: list[tuple[float, float, float, float, float, float, float | None]] = []
        status_texts: list[str] = []
        line_errors: list[str] = []

        for raw_line in raw_lines:
            if not raw_line.strip():
                continue
            try:
                text = raw_line.decode(self.encoding, errors="strict").strip()
            except UnicodeDecodeError as exc:
                self.total_decode_failures += 1
                bad_cnt = raw_line.decode(self.encoding, errors="replace").count("\ufffd")
                self.total_bad_bytes += max(1, bad_cnt)
                line_errors.append(f"编码解码失败({self.encoding}): {exc}; 原始前16字节={raw_line[:16]!r}")
                continue
            m = self._regex.fullmatch(text)
            if m is None:
                for rx in self._extra_regexes:
                    m = rx.fullmatch(text)
                    if m is not None:
                        break
            if m:
                groups = m.groups()
                vals = [float(x) for x in groups[:6]]
                # 实测预烧固件 Acel/Gyro 行为 6 个值无温度（group 仅 6 个），此时 temp 记 None；
                # 课件格式第 7 组为温度：already_celsius 下已是摄氏度，严禁二次换算 raw/340+36.53
                temp: float | None = float(groups[6]) if len(groups) >= 7 else None
                if temp is not None and self.temp_input_mode == "raw_register":
                    temp = temp / 340.0 + 36.53
                parsed_rows.append((vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], temp))
            elif text.startswith(self._status_prefixes):
                status_texts.append(text)
            else:
                line_errors.append(f"格式不匹配: {text[:120]}")

        for msg in line_errors[:20]:
            self._record_error(result, msg)
        if len(line_errors) > 20:
            extra = len(line_errors) - 20
            self.total_errors += extra
            self.recent_errors.append(f"...本批另有 {extra} 条解析错误已折叠")

        for text in status_texts:
            result.status_messages.append(text)
            self.total_status += 1

        # 同一批字节中解析出的多行若共享同一到达时刻，用标称采样周期回填间隔，避免 t_ms 全部相同
        now_ms = int(time.monotonic() * 1000)
        n = len(parsed_rows)
        for idx, (ax, ay, az, gx, gy, gz, temp) in enumerate(parsed_rows):
            t_ms = now_ms - (n - 1 - idx) * self._sample_period_ms
            if t_ms <= self._last_t_ms:
                t_ms = self._last_t_ms + 1
            self._last_t_ms = t_ms
            result.samples.append(
                SensorSample(t_ms=t_ms, acc=(ax, ay, az), gyro=(gx, gy, gz), temp=temp, seq=self.total_samples + idx)
            )
        self.total_samples += n
        return result

    def flush_pending(self) -> ParseResult:
        """连接关闭时处理缓冲区末尾无换行的残行（若符合完整格式则保留）。"""
        result = ParseResult()
        tail = bytes(self._buffer)
        self._buffer.clear()
        if tail and not self._discarding_long_line:
            tail_lf = tail + b"\n"
            result = self.feed(tail_lf)
        return result

    def _record_error(self, result: ParseResult, message: str) -> None:
        self.total_errors += 1
        self.recent_errors.append(message)
        if len(result.errors) < 50:
            result.errors.append(message)
