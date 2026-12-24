import random

from host.protocol_parser import (
    DEFAULT_SAMPLE_PATTERN,
    ProtocolParser,
    build_calibrate_command,
    build_start_command,
    build_stop_command,
)

LINE1 = "加速度: -12008 3534 -9956 陀螺仪 -66 -4 0 温度 26.65"
LINE2 = "加速度: 123 -456 7890 陀螺仪 12 -34 56 温度 -3.25"


def test_full_lines_and_crlf():
    parser = ProtocolParser(encoding="utf-8")
    res = parser.feed(f"{LINE1}\r\n{LINE2}\r\n".encode("utf-8"))
    assert len(res.samples) == 2
    assert res.errors == []
    s0 = res.samples[0]
    assert s0.acc == (-12008, 3534, -9956)
    assert s0.gyro == (-66, -4, 0)
    assert s0.temp == 26.65
    assert s0.as_six_vector() == [-12008, 3534, -9956, -66, -4, 0]


def test_incremental_byte_by_byte_and_random_chunks():
    payload = (f"{LINE1}\n{LINE2}\n").encode("utf-8")
    for chunk_mode in ("byte", "random"):
        parser = ProtocolParser(encoding="utf-8")
        samples = []
        errors = []
        if chunk_mode == "byte":
            chunks = [payload[i : i + 1] for i in range(len(payload))]
        else:
            rng = random.Random(7)
            chunks = []
            pos = 0
            while pos < len(payload):
                step = rng.randint(1, 5)
                chunks.append(payload[pos : pos + step])
                pos += step
        for c in chunks:
            res = parser.feed(c)
            samples.extend(res.samples)
            errors.extend(res.errors)
        assert errors == []
        assert len(samples) == 2
        assert samples[1].gyro == (12, -34, 56)


def test_chinese_multibyte_split_and_gbk():
    raw = LINE1.encode("utf-8")
    # 找到“加”字起始位置并在其 3 字节编码中间切开
    first_byte = raw[0]
    assert first_byte == "加".encode("utf-8")[0]
    p1 = ProtocolParser(encoding="utf-8")
    r1 = p1.feed(raw[:1])
    r2 = p1.feed(raw[1:2])
    r3 = p1.feed(raw[2:] + b"\n")
    assert r1.samples == [] and r2.samples == []
    assert len(r3.samples) == 1
    assert r3.errors == []

    gbk_line = "正在采集\n加速度: 1 -2 3 陀螺仪 4 5 6 温度 30.1\n".encode("gbk")
    p2 = ProtocolParser(encoding="gbk")
    samples, statuses, errors = [], [], []
    for i in range(0, len(gbk_line), 2):
        res = p2.feed(gbk_line[i : i + 2])
        samples.extend(res.samples)
        statuses.extend(res.status_messages)
        errors.extend(res.errors)
    assert errors == []
    assert any("正在采集" in s for s in statuses)
    assert len(samples) == 1


def test_status_lines_bad_lines_and_bounded_errors():
    parser = ProtocolParser(encoding="utf-8", error_history_limit=5)
    text = "\n".join(
        [
            "正在采集",
            "加速度: bad x y 陀螺仪 1 2 3 温度 25",
            "totally broken line",
            LINE1,
            "",
        ]
    )
    res = parser.feed((text + "\n").encode("utf-8"))
    assert len(res.samples) == 1
    assert any("正在采集" in s for s in res.status_messages)
    assert len(res.errors) >= 2
    assert parser.total_errors == 2
    # 再制造大量坏行，验证 recent_errors 有限记录不无限增长
    for i in range(50):
        parser.feed(f"bad line {i}\n".encode())
    assert len(parser.recent_errors) <= 5


def test_max_line_length_protection_and_recovery():
    parser = ProtocolParser(encoding="utf-8", max_line_bytes=128)
    res = parser.feed(b"A" * 5000)
    assert parser.total_errors >= 1
    assert len(parser._buffer) <= 128
    res2 = parser.feed(b"\r\n" + f"{LINE2}\n".encode("utf-8"))
    assert len(res2.samples) == 1
    assert res2.samples[0].acc == (123, -456, 7890)


def test_commands_centralized():
    assert build_start_command(encoding="utf-8") == "开始\n".encode("utf-8")
    assert build_stop_command(encoding="gbk", line_ending="\r\n") == "结束\r\n".encode("gbk")
    assert build_calibrate_command() == "校准\n".encode("utf-8")
    assert "陀螺仪" in DEFAULT_SAMPLE_PATTERN
