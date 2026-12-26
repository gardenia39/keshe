"""原始字节被动抓包工具：同时保存未修改的 .bin 和可读 .txt 日志。

默认完全被动接收，不发送任何字节；只有显式传入 --send 才会在串口打开并稳定后发送一次指定文本。
安全红线：拒绝把抓包输出写到 DAPLink MSD 烧录盘（实测为 E:，不固定盘符）根目录下。

用法示例（在 gesture_recognition 目录下 PowerShell 执行）：
    py tools/raw_serial_capture.py --port COM3 --baud 921600 --duration 10 --out logs/test_921600
    py tools/raw_serial_capture.py --port COM3 --baud 115200 --duration 10 --out logs/test_115200
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SUFFIX_MAP = {
    "none": b"",
    "\\r\\n": b"\r\n",
    "\r\n": b"\r\n",
    "\\n": b"\n",
    "\n": b"\n",
}


def normalize_suffix(text: str) -> bytes:
    key = text.strip()
    if key in SUFFIX_MAP:
        return SUFFIX_MAP[key]
    if text in SUFFIX_MAP:
        return SUFFIX_MAP[text]
    raise ValueError(f"不支持的 --send-suffix: {text!r}，可选 none / \\r\\n / \\n")


def check_output_path(out_prefix: str | Path) -> Path:
    p = Path(out_prefix)
    # 安全红线：禁止默认把文件写到 E: 盘（实测 DAPLink MSD 盘符）；盘符本身可变，用户可用其他目录
    if p.drive.upper().rstrip(":") == "E":
        raise ValueError(f"安全红线：拒绝将抓包文件写入 E: 盘（DAPLink MSD 烧录盘非数据源），请改用项目内 logs/ 目录: {out_prefix}")
    return p


def format_segment(elapsed_s: float, chunk: bytes, encoding: str) -> str:
    hex_str = chunk.hex(" ").upper()
    decoded = chunk.decode(encoding, errors="replace").replace("\r", "\\r").replace("\n", "\\n")
    return f"[{elapsed_s:8.3f}s] 本次收到 {len(chunk)} 字节 | HEX: {hex_str} | 解码文本({encoding}, errors=replace): {decoded}"


def summarize_capture(raw: bytes, encoding: str) -> str:
    total_bytes = len(raw)
    total_lines = raw.count(b"\n")
    lines = [
        f"抓取结束统计：总字节数 = {total_bytes}，总行数（按 \\n 粗计） = {total_lines}",
    ]
    if total_bytes == 0:
        lines.append("串口已打开但 0 字节到达（这不代表波特率一定错，优先检查供电、接线、交叉 TX/RX 和目标板是否在发数据）")
        return "\n".join(lines)

    preview = raw.decode(encoding, errors="replace").splitlines()[:20]
    lines.append(f"前 {len(preview)} 行预览（encoding={encoding}, errors=replace）：")
    for idx, line in enumerate(preview, 1):
        lines.append(f"  {idx:02d}: {line[:200]}")
    return "\n".join(lines)


def capture(
    port: str,
    baud: int,
    duration: float = 10.0,
    encoding: str = "utf-8",
    out: str = "logs/raw_capture",
    send: str | None = None,
    send_encoding: str = "utf-8",
    send_suffix: str = "none",
    send_delay_s: float = 0.5,
) -> tuple[Path, Path, int]:
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("未安装 pyserial，请先在虚拟环境执行 pip install pyserial") from exc

    out_path = check_output_path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path = out_path.with_suffix(".bin")
    txt_path = out_path.with_suffix(".txt")
    suffix_bytes = normalize_suffix(send_suffix)

    ser = serial.Serial(
        port=port,
        baudrate=int(baud),
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=0.1,
        write_timeout=1.0,
        dsrdtr=False,
        rtscts=False,
        xonxoff=False,
    )
    ser.setDTR(True)
    ser.reset_input_buffer()
    print(f"已打开 {port} @ {baud} 8N1（已拉高 DTR，被动监听 {duration:.1f}s）-> {bin_path} / {txt_path}")
    raw_all = bytearray()
    t0 = time.monotonic()
    send_at = t0 + max(0.0, send_delay_s) if send is not None else None
    send_done = send is None

    try:
        with bin_path.open("wb") as fbin, txt_path.open("w", encoding="utf-8") as ftxt:
            ftxt.write(f"# raw capture port={port} baud={baud} 8N1 start_monotonic={t0:.3f}\n")
            while time.monotonic() - t0 < float(duration):
                now = time.monotonic()
                if not send_done and send_at is not None and now >= send_at:
                    payload = send.encode(send_encoding) + suffix_bytes
                    ser.write(payload)
                    ftxt.write(f"[{now - t0:8.3f}s] >>> 已按 --send 发送 {len(payload)} 字节 ({send_encoding}{send_suffix}): {payload.hex(' ').upper()}\n")
                    ftxt.flush()
                    send_done = True
                chunk = ser.read(4096)
                if chunk:
                    elapsed = time.monotonic() - t0
                    fbin.write(chunk)
                    fbin.flush()
                    raw_all.extend(chunk)
                    ftxt.write(format_segment(elapsed, chunk, encoding) + "\n")
                    ftxt.flush()
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，提前结束抓包并保存已收到的数据……")
    finally:
        ser.close()

    summary = summarize_capture(bytes(raw_all), encoding)
    print(summary)
    return bin_path, txt_path, len(raw_all)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="原始串口被动抓包（默认不发任何字节，不触碰 E: 盘）")
    parser.add_argument("--port", default="COM3", help="串口号（默认示例 COM3，2026-12-24 实测 DAPLink CDC，可自行指定其他端口）")
    parser.add_argument("--baud", type=int, required=True, help="波特率（必填，如 921600 或 115200，不设无提示默认）")
    parser.add_argument("--duration", type=float, default=10.0, help="抓包时长秒数（默认 10）")
    parser.add_argument("--encoding", choices=["utf-8", "gbk"], default="utf-8", help="可读日志解码编码（默认 utf-8）")
    parser.add_argument("--out", default="logs/raw_capture", help="输出文件前缀（生成 <prefix>.bin 与 <prefix>.txt）")
    parser.add_argument("--send", default=None, help="可选：显式指定要发送的文本；不传则一个字节都不发")
    parser.add_argument("--send-encoding", choices=["utf-8", "gbk"], default="utf-8", help="--send 文本编码")
    parser.add_argument("--send-suffix", default="none", help="--send 行尾后缀：none / \\r\\n / \\n（默认 none）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.duration <= 0:
        print("--duration 必须大于 0", file=sys.stderr)
        return 2
    try:
        capture(
            port=args.port,
            baud=args.baud,
            duration=args.duration,
            encoding=args.encoding,
            out=args.out,
            send=args.send,
            send_encoding=args.send_encoding,
            send_suffix=args.send_suffix,
        )
    except Exception as exc:
        print(f"抓包失败: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
