import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication

from host.app_controller import AppController
from host.ui.main_window import MainWindow

FAKE_INFOS = [
    {
        "device": "COM3",
        "description": "USB 串行设备 (COM3)",
        "hwid": "USB VID:PID=0D28:0204",
        "vid": 0x0D28,
        "pid": 0x0204,
        "serial_number": "SN1",
    },
    {
        "device": "COM5",
        "description": "蓝牙链接上的标准串行 (COM5)",
        "hwid": r"BTHENUM\{00001101}",
        "vid": None,
        "pid": None,
        "serial_number": "",
    },
    {
        "device": "COM6",
        "description": "蓝牙链接上的标准串行 (COM6)",
        "hwid": r"BTHENUM\{00001101}_LOCAL",
        "vid": None,
        "pid": None,
        "serial_number": "",
    },
]


def _make_window(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr("host.ui.main_window.list_serial_port_infos", lambda: FAKE_INFOS)
    win = MainWindow(controller=AppController())
    return app, win


def test_daplink_autopreselect_bluetooth_hint_and_raw_view(monkeypatch):
    app, win = _make_window(monkeypatch)
    try:
        assert win.port_combo.currentText() == "COM3"
        assert "已识别到 DAPLink 串口" in win.port_hint_label.text()
        assert win.baud_combo.isEditable()
        texts = [win.baud_combo.itemText(i) for i in range(win.baud_combo.count())]
        assert "921600" in texts and "115200" in texts

        # 手动选择蓝牙串口时给出非默认设备提示
        win.port_combo.setCurrentText("COM5")
        assert "蓝牙串口" in win.port_hint_label.text()
        win.port_combo.setCurrentText("COM3")

        line = "加速度: -12008 3534 -9956 陀螺仪 -66 -4 0 温度 26.65"
        payload = ("正在采集\n" + line + "\n坏行\xff\xfe测试\n").encode("utf-8")
        # 切成两半喂入，验证 UI 层原始缓冲也支持半行拼接
        half = len(payload) // 2
        win._on_raw_bytes(payload[:half])
        win._on_raw_bytes(payload[half:])
        raw_text_all = win.raw_view_edit.toPlainText()
        assert "正在采集" in raw_text_all and line in raw_text_all and "坏行" in raw_text_all

        # 只显示解析后的传感器数据
        win.raw_parsed_only_check.setChecked(True)
        raw_text_filtered = win.raw_view_edit.toPlainText()
        assert line in raw_text_filtered
        assert "正在采集" not in raw_text_filtered and "坏行" not in raw_text_filtered

        # HEX 模式显示原始十六进制
        win.raw_mode_combo.setCurrentText("HEX")
        assert "HEX:" in win.raw_view_edit.toPlainText()
    finally:
        win.close()
        app.processEvents()


def test_clear_curve_button_clears_controller_buffer_not_repopulated(monkeypatch):
    import time
    from common.types import SensorSample

    app, win = _make_window(monkeypatch)
    try:
        # 直接走控制器接收字节入口填充曲线缓冲（先挂上解析器，不开后台线程保证计数确定）
        from host.protocol_parser import ProtocolParser

        win.controller.parser = ProtocolParser.from_app_config(win.controller.app_config)
        batch = "".join(f"Acel: {i} {i} 16000    Gyro: 0 0 0\n" for i in range(20)).encode("ascii")
        win.controller._on_bytes(batch)
        assert len(win.controller.get_plot_snapshot()[0]) == 20
        win._refresh_waveform()
        assert len(win.six_plot._curves[0].xData) == 20

        # 点击清空按钮后，控制器缓冲与控件曲线都必须为空，且定时刷新不会再把旧曲线画回来
        total_before = win.controller.total_samples
        win.clear_plot_btn.click()
        assert len(win.controller.get_plot_snapshot()[0]) == 0
        x_len = lambda c: 0 if c.xData is None else len(c.xData)
        assert all(x_len(c) == 0 for c in win.six_plot._curves)
        win._refresh_waveform()
        assert all(x_len(c) == 0 for c in win.six_plot._curves)
        assert win.controller.total_samples == total_before  # 累计样本计数不应被清掉

        # 新样本到达后只绘制新数据（切到原始数值模式验证精确值不变形）
        win.plot_mode_combo.setCurrentText("原始数值 (LSB)")
        win.controller._on_bytes(b"Acel: 99 1 16000    Gyro: 1 2 3\n")
        win._refresh_waveform()
        assert len(win.six_plot._curves[0].xData) == 1
        assert win.six_plot._curves[0].yData[0] == 99.0
    finally:
        win.close()
        app.processEvents()


def test_plot_non_negative_x_manual_zoom_stability_and_baseline_visibility(monkeypatch):
    import numpy as np
    from host.protocol_parser import ProtocolParser

    app, win = _make_window(monkeypatch)
    try:
        win.controller.parser = ProtocolParser.from_app_config(win.controller.app_config)

        # 1) 去基线偏移默认模式下：大直流基线 az=-14000 + 波动 ±1000，显示偏移应接近 ±1000 且居中在 0 附近
        lines = "".join(f"Acel: 0 -7000 {-14000 + (1000 if i % 2 else -1000)}    Gyro: {10 if i % 2 else -10} 2 -3\n" for i in range(30))
        win.controller._on_bytes(lines.encode("ascii"))
        assert win.plot_mode_combo.currentText() == "去基线偏移 (LSB)"
        win._refresh_waveform()
        az_curve = win.six_plot._curves[2]
        assert max(az_curve.yData) >= 800 and min(az_curve.yData) <= -800
        assert abs(float(np.median(az_curve.yData))) < 1.0
        # 6 行独立 ViewBox：ax 与 gyro 不共享同一个纵轴缩放
        assert win.six_plot._plot_items[0].getViewBox() is not win.six_plot._plot_items[3].getViewBox()

        # 2) X 轴视图左边界永远非负（无负刻度），且所有曲线 x 非负
        vb0 = win.six_plot._plot_items[0].getViewBox()
        assert vb0.viewRange()[0][0] >= 0.0
        assert min(az_curve.xData) >= 0.0

        # 3) 模拟用户滚轮缩小视图 -> 自动跟随自动取消，历史点横坐标固定不漂移、不截断
        first_x_before = list(win.six_plot._curves[0].xData)
        win.auto_follow_check.setChecked(True)
        assert win.six_plot.auto_follow
        win.six_plot._emit_manual_range()  # 等价于 ViewBox sigRangeChangedManually 触发
        assert not win.auto_follow_check.isChecked()
        assert not win.six_plot.auto_follow

        vb0.setXRange(0.0, 60.0, padding=0.0)  # 用户手动把 X 轴缩小到 60 秒宽
        lines2 = "".join(f"Acel: {100 + i} 1 16000    Gyro: 0 0 0\n" for i in range(20))
        win.controller._on_bytes(lines2.encode("ascii"))
        win._refresh_waveform()
        xs_after = list(win.six_plot._curves[0].xData)
        assert len(xs_after) > len(first_x_before)  # 缩小后能继续看到后续新点，不被旧窗口截掉
        # 原有旧点的横坐标保持不变（固定原点，不随最老点滑动而左移）
        assert np.allclose(xs_after[: len(first_x_before)], first_x_before)
        assert min(xs_after) >= 0.0
        assert tuple(vb0.viewRange()[0]) == (0.0, 60.0)
    finally:
        win.close()
        app.processEvents()


def test_plot_zoom_on_any_row_no_negative_axis_no_clipping_or_jump(monkeypatch):
    import numpy as np

    app, win = _make_window(monkeypatch)
    try:
        sp = win.six_plot
        assert win.controller.get_plot_snapshot()[0].size == 0
        assert win.controller._plot_t.maxlen >= 20000

        for pi in sp._plot_items:
            vb = pi.getViewBox()
            assert vb.mouseEnabled() == [True, False]
            assert vb.state["limits"]["xLimits"][0] == 0.0

        # 直接模拟用户把视图往负方向拉 / 大幅缩小，ViewBox 下限强制 xMin=0，绝不出现负刻度
        vb0 = sp._plot_items[0].getViewBox()
        vb0.setXRange(-50.0, 80.0, padding=0.0)
        assert vb0.viewRange()[0][0] >= 0.0

        # 超过旧上限（1000 点）的长历史在手动缩小视角下完整保留，横坐标不左移
        t_ms = np.arange(3000, dtype=np.float64) * 100.0
        vals = np.vstack([np.sin(np.arange(3000) * 0.05 + k) * (k + 1) * 500 for k in range(6)])
        sp.update_data(t_ms, vals, auto_follow=True)
        vb0.setXRange(0.0, 250.0, padding=0.0)
        win.auto_follow_check.setChecked(False)
        sp.update_data(t_ms, vals, auto_follow=False)
        assert len(sp._curves[0].xData) == 3000
        assert float(sp._curves[0].xData[0]) == 0.0
        assert float(sp._curves[0].xData[-1]) == 299.9

        # 在任意一行（如第 3 行 gy）手动缩放，都能触发窗口取消自动跟随，下一帧不把用户视角拉回
        vb2 = sp._plot_items[2].getViewBox()
        vb2.sigRangeChangedManually.emit(vb2)
        assert not win.auto_follow_check.isChecked()
        assert not sp.auto_follow
        win._refresh_waveform(force=True)
        assert tuple(vb0.viewRange()[0]) == (0.0, 250.0)
        assert vb0.viewRange()[0][0] >= 0.0
    finally:
        win.close()
        app.processEvents()


def test_csv_file_driven_waveform_and_result_card(monkeypatch, tmp_path):
    import csv
    import numpy as np
    from common.types import Prediction

    app, win = _make_window(monkeypatch)
    try:
        csv_path = tmp_path / "sample_left.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz", "temp"])
            for i in range(60):
                w.writerow([1000 + i * 27, 100 * i, -50 * i, 17000 + i, 2, -3, 5, 23.5])

        win._selected_csv = str(csv_path)
        win._show_csv_waveform(str(csv_path))
        assert win._plot_paused is True  # 查看文件波形时不被实时串口刷新覆盖
        curve = win.six_plot._curves[0]
        assert len(curve.xData) == 60
        assert abs(float(curve.xData[0])) < 1e-6
        xr = win.six_plot._plot_items[0].getViewBox().viewRange()[0]
        assert xr[0] == 0.0 and xr[1] >= 1.0

        pred = Prediction(
            label="left_swipe",
            display_name="向左挥",
            confidence=0.82,
            probs={"left_swipe": 0.82, "right_swipe": 0.18, "up_swipe": 0.0, "down_swipe": 0.0, "circle_cw": 0.0, "other": 0.0},
            source="pc",
            timestamp_ms=1700000000000,
        )
        win._on_offline_result(pred, "离线文件识别完成：向左挥（82.0%）")
        assert "向左挥" in win.big_result_label.text()
        assert win.conf_bar.value() == 82
        assert abs(win.prob_pie.get_probability("left_swipe") - 0.82) < 1e-6
        assert any("82.0%" in t and "向左挥" in t for t in win.prob_pie.legend_texts())
        assert win.history_table.rowCount() == 1
        assert win.history_table.item(0, 3).text() == "真实模型（文件）"
    finally:
        win.close()
        app.processEvents()


def test_new_connection_resets_stale_plot_view_state(monkeypatch):
    import time
    from common.types import SensorSample

    app, win = _make_window(monkeypatch)
    try:
        # 模拟上次查看 CSV 后留下：暂停刷新、取消自动跟随、原点停在很久之前、视图缩放到别处
        win._plot_paused = True
        win.pause_plot_btn.setText("恢复刷新显示")
        win.auto_follow_check.setChecked(False)
        win.six_plot.auto_follow = False
        win.six_plot._origin_t_ms = time.monotonic() * 1000 - 600000
        win.six_plot._plot_items[0].getViewBox().setXRange(1000.0, 2000.0, padding=0.0)

        win._on_connection_changed(True, "真实串口 COM3 @ 115200（8N1）")
        assert win._plot_paused is False
        assert win.auto_follow_check.isChecked() is True
        assert win.six_plot.auto_follow is True
        assert win.six_plot._origin_t_ms is None

        # 新样本到达后正常画在 [0, 20] 视野内
        win.six_plot.update_data([1000, 1106, 1212], [[1, 2, 3]] * 6, auto_follow=True)
        x = win.six_plot._curves[0].xData
        assert x is not None and len(x) == 3 and x[-1] < 1.0
    finally:
        win.close()
        app.processEvents()


def test_probability_pie_widget_paint_and_update(monkeypatch):
    from PyQt5.QtGui import QImage, QPainter
    from host.ui.widgets import ProbabilityPieWidget

    app = QApplication.instance() or QApplication([])
    labels = ["left_swipe", "right_swipe", "up_swipe", "down_swipe", "circle_cw", "other"]
    names = {"left_swipe": "向左挥", "right_swipe": "向右挥", "up_swipe": "向上挥", "down_swipe": "向下挥", "circle_cw": "顺时针画圆", "other": "其他"}
    w = ProbabilityPieWidget(labels, names)
    w.resize(560, 215)

    for probs in (
        None,
        {},
        {k: 0.0 for k in labels},
        {"left_swipe": 0.003, "right_swipe": 0.002, "up_swipe": 0.032, "down_swipe": 0.486, "circle_cw": 0.435, "other": 0.042},
    ):
        w.set_probabilities(probs)
        img = QImage(w.width(), w.height(), QImage.Format_RGB32)
        painter = QPainter(img)
        w.render(painter)
        painter.end()
        assert not img.isNull()

    w.set_probabilities({"left_swipe": 0.7, "other": 0.3})
    assert abs(sum(w.get_probability(l) for l in labels) - 1.0) < 1e-6
    assert w.get_probability("left_swipe") == 0.7


def test_zero_byte_5s_yellow_warning_offscreen(monkeypatch):
    app, win = _make_window(monkeypatch)
    try:
        monkeypatch.setattr(AppController, "is_connected", property(lambda self: True))
        # 仅真实串口模式，连接打开即视为真实串口连接
        monkeypatch.setattr(AppController, "total_bytes_received", property(lambda self: 0))
        monkeypatch.setattr(AppController, "connected_elapsed_s", property(lambda self: 6.0))

        win._check_zero_byte_warning()
        assert "暂未收到目标板数据" in win.statusBar().currentMessage()
        assert "fff3cd" in win.statusBar().styleSheet()
        assert "fff3cd" in win.conn_status_label.styleSheet()
    finally:
        win.close()
        app.processEvents()
