"""只读枚举 Windows/系统串口：绝不 open 任何串口、绝不写入任何字节。

用法（在 gesture_recognition 目录下）：
    py tools/list_serial_ports.py
    py tools/list_serial_ports.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from host.serial_transport import (  # noqa: E402
    DEFAULT_DAPLINK_PID,
    DEFAULT_DAPLINK_VID,
    TAG_BLUETOOTH,
    TAG_RECOMMENDED,
    classify_port_tag,
    list_serial_port_infos,
)


def build_port_rows(
    infos: list[dict],
    vid: int = DEFAULT_DAPLINK_VID,
    pid: int = DEFAULT_DAPLINK_PID,
) -> list[dict]:
    rows = []
    for info in infos:
        tag = classify_port_tag(info, vid=vid, pid=pid)
        row = dict(info)
        row["vid_hex"] = f"0x{int(info['vid']):04X}" if info.get("vid") is not None else None
        row["pid_hex"] = f"0x{int(info['pid']):04X}" if info.get("pid") is not None else None
        row["tag"] = tag
        if tag == TAG_RECOMMENDED:
            row["recommendation_note"] = "已识别到 DAPLink 串口（自动推荐）"
        elif tag == TAG_BLUETOOTH:
            row["recommendation_note"] = "蓝牙串口，非本项目默认设备"
        else:
            row["recommendation_note"] = ""
        rows.append(row)
    return rows


def collect_rows(vid: int = DEFAULT_DAPLINK_VID, pid: int = DEFAULT_DAPLINK_PID) -> list[dict]:
    return build_port_rows(list_serial_port_infos(), vid=vid, pid=pid)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="只读枚举串口（不打开任何端口）")
    parser.add_argument("--json", action="store_true", help="仅输出机器可读 JSON")
    args = parser.parse_args(argv)

    rows = collect_rows()
    recommended = [r["device"] for r in rows if r["tag"] == TAG_RECOMMENDED]
    payload = {
        "daplink_filter": {"vid": "0x0D28", "pid": "0x0204", "vid_dec": DEFAULT_DAPLINK_VID, "pid_dec": DEFAULT_DAPLINK_PID},
        "recommended_ports": recommended,
        "auto_select_note": "唯一匹配时界面默认预选；多个匹配时列出候选由用户选择" if len(recommended) != 1 else "已找到唯一 DAPLink 端口，界面默认预选",
        "ports": rows,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if not rows:
        print("未枚举到任何串口（请确认 DAPLink 已插入 USB，或 pyserial 已安装）。")
    for r in rows:
        vid_s = f"{r['vid_hex']}({r['vid']})" if r["vid"] is not None else "None"
        pid_s = f"{r['pid_hex']}({r['pid']})" if r["pid"] is not None else "None"
        print(
            f"{r['device']} | {r['tag'] or '-'} | {r['description']} | VID={vid_s} PID={pid_s} | "
            f"SN={r['serial_number']} | hwid={r['hwid']}"
        )
    print("\n机器可读 JSON（可直接复制）：")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
