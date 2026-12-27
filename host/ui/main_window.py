from __future__ import annotations

import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from common.config import PROJECT_ROOT, load_classes
from common.types import Prediction
from host.app_controller import AppController
from host.serial_transport import (
    TAG_BLUETOOTH,
    TAG_RECOMMENDED,
    classify_port_tag,
    is_bluetooth_port,
    is_daplink_port,
    list_serial_port_infos,
)
from host.ui.widgets import PLOT_MODES, ModeBadge, ProbabilityPieWidget, SixChannelPlot
from runtime.online_engine import REJECTED_LABEL


class MainWindow(QMainWindow):
    def __init__(self, controller: AppController | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller or AppController()
        self.classes = load_classes()
        self._plot_paused = False
        self._selected_csv = ""
        self._denoise_dialog = None
        self._closed = False
        self._port_manual_selected = False
        self._port_infos: list[dict] = []
        self._raw_view_buf = bytearray()
        self._raw_line_cache: deque[tuple[str, bytes]] = deque(maxlen=400)
        p_cfg = self.controller.app_config.get("protocol", {})
        sample_pats = [p_cfg.get("sample_regex", "")] + list(p_cfg.get("extra_sample_patterns") or [])
        self._sample_res = [re.compile(p) for p in sample_pats if p]
        self._raw_stat_bytes = 0
        self._raw_stat_lines = 0
        self._raw_stat_last = (time.monotonic(), 0, 0)
        self._zero_byte_warned = False

        self.setWindowTitle("基于 STM32F429 与 MPU6050 的手势识别系统 - 主界面")
        self.resize(1360, 980)
        self._build_ui()
        self._connect_signals()
        self.controller.auto_load_real_model()
        self._refresh_model_status_label()

        ui_cfg = self.controller.app_config.get("ui", {})
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(int(ui_cfg.get("plot_refresh_ms", 40)))
        self._refresh_timer.timeout.connect(self._refresh_waveform)
        self._refresh_timer.start()

        self._diag_timer = QTimer(self)
        self._diag_timer.setInterval(1000)
        self._diag_timer.timeout.connect(self._on_diag_tick)
        self._diag_timer.start()

        self._refresh_ports()
        self._update_mode_badge()
        self._sync_button_states()

    def _build_ui(self) -> None:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        central = QWidget()
        central.setStyleSheet(
            "QGroupBox { border: 1px solid #c8ccd0; border-radius: 6px; margin-top: 12px; background: #ffffff; }"
            "QGroupBox::title { font-weight: bold; subcontrol-origin: margin; left: 10px; padding: 0 5px; }"
        )
        outer = QHBoxLayout(central)
        outer.setContentsMargins(12, 8, 12, 10)
        outer.setSpacing(12)
        scroll.setWidget(central)
        self.setCentralWidget(scroll)

        left_col = QVBoxLayout()
        left_col.setSpacing(8)
        right_col = QVBoxLayout()
        right_col.setSpacing(8)
        outer.addLayout(left_col, 6)
        outer.addLayout(right_col, 5)

        # 1. 串口连接（保留真实串口查看实时波形；硬件控制与采集状态区已移除）
        conn_box = QGroupBox("1. 串口连接（仅用于查看实时串口波形，非必需）")
        form1 = QFormLayout(conn_box)
        form1.setContentsMargins(12, 14, 12, 10)
        form1.setVerticalSpacing(6)
        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        self.refresh_ports_btn = QPushButton("刷新")
        port_row = QHBoxLayout()
        port_row.setContentsMargins(0, 0, 0, 0)
        port_row.addWidget(self.port_combo, 1)
        port_row.addWidget(self.refresh_ports_btn)
        self.port_hint_label = QLabel("")
        self.port_hint_label.setWordWrap(True)
        self.port_hint_label.setStyleSheet("color: #555555; font-size: 12px;")
        port_col = QVBoxLayout()
        port_col.setContentsMargins(0, 0, 0, 0)
        port_col.setSpacing(2)
        port_col.addLayout(port_row)
        port_col.addWidget(self.port_hint_label)
        self.baud_combo = QComboBox()
        self.baud_combo.setEditable(True)
        baud_cands = self.controller.app_config.get("serial", {}).get("baudrate_candidates", [921600, 115200])
        self.baud_combo.addItems([str(b) for b in baud_cands])
        default_baud = self.controller.app_config.get("serial", {}).get("baudrate")
        if default_baud is not None:
            self.baud_combo.setCurrentText(str(default_baud))
        self.encoding_combo = QComboBox()
        self.encoding_combo.addItems(["utf-8", "gbk"])
        self.open_btn = QPushButton("打开连接")
        self.close_conn_btn = QPushButton("关闭连接")
        conn_btns = QHBoxLayout()
        conn_btns.setContentsMargins(0, 0, 0, 0)
        conn_btns.addWidget(self.open_btn)
        conn_btns.addWidget(self.close_conn_btn)
        conn_wrap = QWidget()
        conn_wrap.setLayout(conn_btns)
        self.conn_status_label = QLabel("未连接")
        self.conn_status_label.setWordWrap(True)
        self.link_stats_label = QLabel("实时数据：未连接串口")
        self.link_stats_label.setStyleSheet("color: #444444;")
        form1.addRow("串口号：", port_col)
        form1.addRow("波特率：", self.baud_combo)
        form1.addRow("编码：", self.encoding_combo)
        form1.addRow("连接：", conn_wrap)
        form1.addRow("状态：", self.conn_status_label)
        form1.addRow("数据：", self.link_stats_label)
        conn_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        left_col.addWidget(conn_box, 0)

        # 2. 离线数据文件识别（用户提供 CSV 的主入口）
        off_box = QGroupBox("2. 离线数据文件识别（用户直接提供 CSV）")
        ov = QVBoxLayout(off_box)
        ov.setContentsMargins(12, 14, 12, 10)
        ov.setSpacing(6)
        off_btns = QHBoxLayout()
        self.select_file_btn = QPushButton("选择 CSV 文件")
        self.recognize_file_btn = QPushButton("开始识别")
        self.recognize_file_btn.setStyleSheet("font-weight: bold; padding: 5px 16px;")
        self.recognize_file_btn.setToolTip("对选中的 CSV 文件运行真实模型识别，结果同步显示在右侧识别面板")
        off_btns.addWidget(self.select_file_btn)
        off_btns.addWidget(self.recognize_file_btn)
        off_btns.addStretch(1)
        self.offline_path_label = QLabel("未选择文件（默认目录 data/raw，选择后自动绘制波形）")
        self.offline_path_label.setWordWrap(True)
        self.offline_result_label = QLabel("结果提示：请选择 CSV 文件后点击“开始识别”")
        self.offline_result_label.setWordWrap(True)
        self.offline_result_label.setStyleSheet(
            "color: #37474f; background: #f2f5f8; border: 1px solid #dde3ea; border-radius: 4px; padding: 6px;"
        )
        ov.addLayout(off_btns)
        ov.addWidget(self.offline_path_label)
        ov.addWidget(self.offline_result_label)
        off_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        left_col.addWidget(off_box, 0)

        # 3. 波形显示区
        ui_cfg = self.controller.app_config.get("ui", {})
        window_s = float(ui_cfg.get("plot_window_s", 20.0))
        plot_box = QGroupBox("3. 波形显示区（每通道独立纵轴）")
        plot_layout = QVBoxLayout(plot_box)
        plot_layout.setContentsMargins(12, 14, 12, 10)
        plot_layout.setSpacing(6)
        plot_top = QHBoxLayout()
        plot_top.setContentsMargins(0, 0, 0, 0)
        self.pause_plot_btn = QPushButton("暂停刷新显示")
        self.clear_plot_btn = QPushButton("清空曲线")
        self.denoise_btn = QPushButton("去噪效果可视化")
        self.denoise_btn.setToolTip("打开原始信号与去噪后信号的对比视图（复用模型中值+低通去噪链路，支持调参预览和导出报告插图）")
        self.plot_mode_combo = QComboBox()
        self.plot_mode_combo.addItems(list(PLOT_MODES))
        self.plot_mode_combo.setToolTip("去基线偏移：减去各通道窗口中位数，突出动作变化；仅改变绘图显示，不改变模型输入原始 LSB")
        self.auto_follow_check = QCheckBox("自动跟随时间")
        self.auto_follow_check.setChecked(True)
        self.auto_follow_check.setToolTip("勾选：显示最近固定时间窗口且横轴 >= 0；滚轮缩放或左右拖动会自动取消勾选并固定当前视角")
        plot_top.addWidget(self.pause_plot_btn)
        plot_top.addWidget(self.clear_plot_btn)
        plot_top.addWidget(self.denoise_btn)
        plot_top.addWidget(QLabel("显示模式："))
        plot_top.addWidget(self.plot_mode_combo)
        plot_top.addWidget(self.auto_follow_check)
        plot_top.addStretch(1)
        self.plot_info_label = QLabel(f"默认窗口 {window_s:.0f} 秒；滚轮仅缩放时间轴，纵轴自动适配")
        self.plot_info_label.setWordWrap(True)
        self.plot_info_label.setStyleSheet("color: #555555; font-size: 12px;")
        self.six_plot = SixChannelPlot(window_s=window_s)
        plot_layout.addLayout(plot_top)
        plot_layout.addWidget(self.plot_info_label)
        plot_layout.addWidget(self.six_plot)
        plot_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        left_col.addWidget(plot_box, 0)

        # 4. 原始接收监视（吸收左栏剩余高度，避免底部留白）
        raw_box = QGroupBox("4. 原始接收监视（串口原始字节）")
        rv = QVBoxLayout(raw_box)
        rv.setContentsMargins(12, 14, 12, 10)
        rv.setSpacing(6)
        raw_opts = QHBoxLayout()
        raw_opts.setContentsMargins(0, 0, 0, 0)
        self.raw_mode_combo = QComboBox()
        self.raw_mode_combo.addItems(["ASCII", "HEX"])
        self.raw_encoding_combo = QComboBox()
        self.raw_encoding_combo.addItems(["utf-8", "gbk"])
        self.raw_encoding_combo.setCurrentText(self.controller.app_config.get("protocol", {}).get("encoding", "utf-8"))
        self.raw_parsed_only_check = QCheckBox("只看解析数据")
        self.raw_parsed_only_check.setToolTip("勾选：仅显示符合数据行格式的行；不勾：显示全部原始行与状态文本")
        self.clear_raw_btn = QPushButton("清空")
        self.raw_rate_label = QLabel("0 B/s | 0 行/s")
        raw_opts.addWidget(QLabel("格式："))
        raw_opts.addWidget(self.raw_mode_combo)
        raw_opts.addWidget(QLabel("编码："))
        raw_opts.addWidget(self.raw_encoding_combo)
        raw_opts.addWidget(self.raw_parsed_only_check)
        raw_opts.addWidget(self.clear_raw_btn)
        raw_opts.addStretch(1)
        raw_opts.addWidget(self.raw_rate_label)
        self.raw_view_edit = QPlainTextEdit()
        self.raw_view_edit.setReadOnly(True)
        self.raw_view_edit.setMaximumBlockCount(500)
        self.raw_view_edit.setMinimumHeight(100)
        self.raw_view_edit.setPlaceholderText("打开串口连接后此处显示原始接收字节；HEX 模式按行显示十六进制")
        rv.addLayout(raw_opts)
        rv.addWidget(self.raw_view_edit, 1)
        left_col.addWidget(raw_box, 1)

        # 5. 识别结果与历史记录（右栏主卡片，历史表格纵向拉伸）
        pred_box = QGroupBox("5. 识别结果与历史记录")
        pv = QVBoxLayout(pred_box)
        pv.setContentsMargins(12, 14, 12, 12)
        pv.setSpacing(7)
        self.mode_badge = ModeBadge()
        pv.addWidget(self.mode_badge)
        self.realtime_check = QCheckBox("串口实时识别（打开连接后自动开启，检测到动作结束即判断）")
        self.realtime_check.setChecked(self.controller.is_acquiring)
        self.realtime_check.setToolTip("勾选后连接串口即实时检测动作分段并自动识别；取消勾选可暂停实时识别（例如专心查看 CSV 文件识别结果时）")
        pv.addWidget(self.realtime_check)
        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        self.load_model_btn = QPushButton("加载/刷新真实模型")
        self.load_model_btn.setToolTip("读取训练导出的 configs/model_config.json 与其 weights_path；训练完成后点此即可热加载，无需重启界面")
        self.model_status_label = QLabel("未加载真实模型：当前为占位分类器（输出非模型识别结果）")
        self.model_status_label.setWordWrap(True)
        self.model_status_label.setStyleSheet("color: #7f4f00;")
        model_row.addWidget(self.load_model_btn)
        model_row.addWidget(self.model_status_label, 1)
        pv.addLayout(model_row)
        self.big_result_label = QLabel("请选择 CSV 文件并点击“开始识别”")
        self.big_result_label.setAlignment(Qt.AlignCenter)
        self.big_result_label.setWordWrap(True)
        self.big_result_label.setStyleSheet("font-size: 24px; font-weight: bold; padding: 6px; color: #263238;")
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setFormat("置信度 %p%")
        self.conf_bar.setMaximumHeight(20)
        pv.addWidget(self.big_result_label)
        pv.addWidget(self.conf_bar)
        self.prob_pie = ProbabilityPieWidget(list(self.classes.labels), dict(self.classes.display_names))
        self.prob_pie.setFixedHeight(215)
        pv.addWidget(self.prob_pie)
        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["时间", "手势", "置信度", "来源"])
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.history_table.setMinimumHeight(180)
        pv.addWidget(self.history_table, 1)
        right_col.addWidget(pred_box, 1)

        # 6. 运行状态与协议日志
        log_box = QGroupBox("6. 运行状态与协议日志")
        lv = QVBoxLayout(log_box)
        lv.setContentsMargins(12, 14, 12, 10)
        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumBlockCount(300)
        self.log_edit.setFixedHeight(135)
        lv.addWidget(self.log_edit)
        right_col.addWidget(log_box, 0)

    def _connect_signals(self) -> None:
        self.refresh_ports_btn.clicked.connect(lambda: self._refresh_ports(reset_manual=True))
        self.port_combo.activated.connect(self._on_port_user_changed)
        self.port_combo.currentIndexChanged.connect(lambda *_: self._update_port_hint())
        self.port_combo.editTextChanged.connect(lambda *_: self._update_port_hint())
        if self.port_combo.lineEdit() is not None:
            self.port_combo.lineEdit().editingFinished.connect(self._on_port_user_changed)
        self.raw_mode_combo.currentIndexChanged.connect(self._rebuild_raw_view)
        self.raw_encoding_combo.currentIndexChanged.connect(self._rebuild_raw_view)
        self.raw_parsed_only_check.toggled.connect(self._rebuild_raw_view)
        self.clear_raw_btn.clicked.connect(self._clear_raw_view)
        self.open_btn.clicked.connect(self._on_open_connection)
        self.close_conn_btn.clicked.connect(self.controller.close_connection)
        self.pause_plot_btn.clicked.connect(self._on_pause_plot)
        self.clear_plot_btn.clicked.connect(self._on_clear_plot)
        self.denoise_btn.clicked.connect(self._on_open_denoise_dialog)
        self.plot_mode_combo.currentTextChanged.connect(self._on_plot_mode_changed)
        self.auto_follow_check.toggled.connect(self._on_auto_follow_toggled)
        self.six_plot.manual_range_changed.connect(self._on_plot_manual_range)
        self.select_file_btn.clicked.connect(self._on_select_file)
        self.recognize_file_btn.clicked.connect(self._on_recognize_file)
        self.load_model_btn.clicked.connect(self._on_load_model_clicked)
        self.realtime_check.toggled.connect(self._on_realtime_toggled)

        c = self.controller
        c.prediction_ready.connect(self._on_prediction)
        c.status_message.connect(self._append_log)
        c.connection_changed.connect(self._on_connection_changed)
        c.acquisition_changed.connect(self._on_acquisition_changed)
        c.parse_stats_changed.connect(self._on_parse_stats)
        c.offline_result.connect(self._on_offline_result)
        c.raw_bytes_received.connect(self._on_raw_bytes)
        c.classifier_changed.connect(self._on_classifier_changed)

    def _on_load_model_clicked(self) -> None:
        ok = self.controller.load_real_model()
        self._refresh_model_status_label()
        self._update_mode_badge()
        if ok:
            self._append_log("手动加载真实模型成功")

    def _on_classifier_changed(self, _is_real: bool, _message: str) -> None:
        self._refresh_model_status_label()
        self._update_mode_badge()

    def _refresh_model_status_label(self) -> None:
        is_real = not self.controller.is_mock_classifier
        self.model_status_label.setText(self.controller.last_model_message)
        self.model_status_label.setStyleSheet("color: #1b5e20;" if is_real else "color: #7f4f00;")

    def _serial_ids(self) -> tuple[int, int]:
        s_cfg = self.controller.app_config.get("serial", {})
        return int(s_cfg.get("daplink_vid", 0x0D28)), int(s_cfg.get("daplink_pid", 0x0204))

    def _refresh_ports(self, reset_manual: bool = True) -> None:
        if reset_manual:
            self._port_manual_selected = False
        current = self.port_combo.currentText().strip()
        vid, pid = self._serial_ids()
        self._port_infos = list_serial_port_infos()
        infos = self._port_infos
        ports = [info["device"] for info in infos]
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        for info in infos:
            tag = classify_port_tag(info, vid=vid, pid=pid)
            self.port_combo.addItem(info["device"], userData=tag)
            tip = f"{info['description']}\nhwid: {info['hwid']}"
            if tag == TAG_RECOMMENDED:
                tip += "\n[已识别到 DAPLink 串口]"
            elif tag == TAG_BLUETOOTH:
                tip += "\n[蓝牙串口，非本项目默认设备]"
            self.port_combo.setItemData(self.port_combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)

        dap_ports = [info["device"] for info in infos if is_daplink_port(info, vid=vid, pid=pid)]
        non_bt_ports = [info["device"] for info in infos if not is_bluetooth_port(info)]
        observed = str(self.controller.app_config.get("serial", {}).get("observed_daplink_com") or "").strip()
        chosen = ""
        if self._port_manual_selected and current in ports:
            chosen = current
        elif len(dap_ports) == 1:
            chosen = dap_ports[0]
        elif current and current in ports:
            chosen = current
        elif len(dap_ports) > 1:
            chosen = non_bt_ports[0] if non_bt_ports else dap_ports[0]
        elif observed and observed in ports:
            chosen = observed
        elif non_bt_ports:
            chosen = non_bt_ports[0]
        elif ports:
            chosen = ports[0]

        self.port_combo.blockSignals(False)
        if chosen:
            self.port_combo.setCurrentText(chosen)
        else:
            self.port_combo.setEditText(current or observed or "")
            self._append_log("未发现已枚举的 COM 口，请检查 DAPLink USB 是否插好，或手动输入真实串口号")
        self._update_port_hint(dap_count=len(dap_ports))

    def _on_port_user_changed(self, *_args) -> None:
        self._port_manual_selected = True
        self._update_port_hint()

    def _update_port_hint(self, dap_count: int | None = None) -> None:
        port = self.port_combo.currentText().strip()
        vid, pid = self._serial_ids()
        matched = next((i for i in self._port_infos if i["device"] == port), None)
        if matched is None:
            self.port_hint_label.setText("手动输入端口（未在系统枚举列表中）" if port else "")
            self.port_hint_label.setStyleSheet("color: #666;")
            return
        tag = classify_port_tag(matched, vid=vid, pid=pid)
        if tag == TAG_RECOMMENDED:
            if dap_count is None or dap_count == 1:
                self.port_hint_label.setText(f"已识别到 DAPLink 串口（{port}，VID 0x0D28 / PID 0x0204），可手动改选")
            else:
                self.port_hint_label.setText(f"{port} 为 DAPLink 串口；存在多个同 VID/PID 设备，请确认选择")
            self.port_hint_label.setStyleSheet("color: #1b5e20;")
        elif tag == TAG_BLUETOOTH:
            self.port_hint_label.setText(f"{port}：蓝牙串口，非本项目默认设备（不建议用于传感器数据）")
            self.port_hint_label.setStyleSheet("color: #8d6e63;")
        else:
            self.port_hint_label.setText(f"{port}：{matched['description']}（非 DAPLink VID/PID 端口）")
            self.port_hint_label.setStyleSheet("color: #555;")

    def _on_open_connection(self) -> None:
        try:
            baud = int(self.baud_combo.currentText().strip())
        except ValueError:
            self._append_log(f"波特率格式无效: {self.baud_combo.currentText()!r}")
            return
        ok = self.controller.open_connection(
            port=self.port_combo.currentText().strip() or None,
            baudrate=baud,
            encoding=self.encoding_combo.currentText(),
        )
        if not ok:
            self._append_log("打开连接未成功，请查看上方日志原因")
        self._update_mode_badge()

    def _on_clear_plot(self) -> None:
        self.controller.clear_plot_buffer()
        self.six_plot.clear()
        self.plot_info_label.setText("曲线已清空，等待新样本（暂停状态则保持空白）" if self._plot_paused else "曲线已清空，横轴从 0 重新计时绘制")

    def _on_plot_mode_changed(self, text: str) -> None:
        self.six_plot.set_mode(text)
        self._refresh_waveform(force=True)
        unit_hint = {
            "去基线偏移 (LSB)": "纵轴为各通道相对窗口中位数的偏移量（单位 LSB，左侧数字仅示偏移值）",
            "原始数值 (LSB)": "纵轴为原始 LSB 数值（左侧数字仅示原始值）",
            "归一化 (z-score)": "纵轴为各通道 z-score 归一化值（无量纲）",
        }.get(text, "")
        self.plot_info_label.setText(f"当前模式：{text}——{unit_hint}")

    def _on_auto_follow_toggled(self, checked: bool) -> None:
        self.six_plot.auto_follow = checked
        if checked:
            self._refresh_waveform(force=True)
            self.plot_info_label.setText(f"自动跟随已开启：显示最近 {self.six_plot.window_s:.0f} 秒，横轴 >= 0")

    def _on_plot_manual_range(self) -> None:
        if self.auto_follow_check.isChecked():
            self.auto_follow_check.setChecked(False)
        self.plot_info_label.setText("已手动缩放/平移并固定当前时间视角（横轴不会小于 0，纵轴自动适配不截断；勾选“自动跟随时间”恢复最新窗口）")

    def _on_pause_plot(self) -> None:
        self._plot_paused = not self._plot_paused
        self.pause_plot_btn.setText("恢复刷新显示" if self._plot_paused else "暂停刷新显示")
        if self._plot_paused:
            self.plot_info_label.setText("实时波形刷新已暂停（不影响文件识别）")
        else:
            self.plot_info_label.setText("已恢复串口实时波形刷新")
            self._refresh_waveform(force=True)

    def _on_select_file(self) -> None:
        default_dir = str(PROJECT_ROOT / "data" / "raw")
        path, _ = QFileDialog.getOpenFileName(self, "选择数据 CSV 文件", default_dir, "CSV 文件 (*.csv)")
        if path:
            self._selected_csv = path
            self.offline_path_label.setText(f"已选择：{Path(path).name}")
            self.offline_path_label.setToolTip(path)
            self._show_csv_waveform(path)

    def _show_csv_waveform(self, path: str) -> None:
        try:
            import numpy as np
            from algorithm.dataset import load_csv_segment

            arr, t_list = load_csv_segment(path)
        except Exception as exc:
            self.plot_info_label.setText(f"CSV 波形读取失败：{exc}")
            self._append_log(f"CSV 波形读取失败: {exc}")
            return
        if len(t_list) < 2:
            self.plot_info_label.setText("CSV 有效数据行不足 2 行，无法绘制波形")
            return
        t = np.asarray(t_list, dtype=np.float64)
        t_rel = t - t[0]
        dur_s = max(1.0, float(t_rel[-1] - t_rel[0]) / 1000.0)
        self._plot_paused = True
        self.pause_plot_btn.setText("恢复刷新显示")
        self.auto_follow_check.setChecked(False)
        self.six_plot.auto_follow = False
        self.six_plot._origin_t_ms = None
        self.six_plot.update_data(t_rel, arr[:, :6].T, auto_follow=False)
        self.six_plot._plot_items[0].getViewBox().setXRange(0.0, dur_s, padding=0.0)
        self.plot_info_label.setText(
            f"正在显示文件 {Path(path).name} 的波形（横轴 0 ~ {dur_s:.2f} s）；点击“恢复刷新显示”切回串口实时波形"
        )
        if self._denoise_dialog is not None and self._denoise_dialog.isVisible():
            self._denoise_dialog.set_csv_path(path)

    def _on_open_denoise_dialog(self) -> None:
        from host.ui.denoise_dialog import DenoiseVisualDialog

        if self._denoise_dialog is None:
            self._denoise_dialog = DenoiseVisualDialog(self.controller, initial_csv=self._selected_csv, parent=self)
        self._denoise_dialog.show()
        self._denoise_dialog.raise_()
        self._denoise_dialog.activateWindow()

    def _on_recognize_file(self) -> None:
        path = self._selected_csv
        if not path:
            self.offline_result_label.setText("请先点击“选择 CSV 文件”选择一个已保存的数据文件。")
            self._append_log("离线识别提示：未选择 CSV 文件")
            return
        if self.controller.is_acquiring:
            self.controller.stop_acquisition()
            self._append_log("已暂停串口实时识别以便查看文件识别结果；如需恢复可重新勾选“串口实时识别”")
        self.controller.recognize_file(path)

    def _on_offline_result(self, pred: object, message: str) -> None:
        self.offline_result_label.setText(message)
        if pred is not None and isinstance(pred, Prediction):
            self._append_log(message)
            self._on_prediction(pred, source_text="真实模型（文件）")
        else:
            self._append_log(f"离线识别未产出结果：{message}")

    def _on_prediction(self, pred: Prediction, source_text: str | None = None) -> None:
        is_rejected = pred.label == REJECTED_LABEL
        if is_rejected:
            self.big_result_label.setText(f"未识别/拒识（最高置信度 {pred.confidence:.1%}）")
            self.big_result_label.setStyleSheet("font-size: 22px; font-weight: bold; color: #8d6e63; padding: 6px;")
        else:
            suffix = "（占位分类·非模型识别）" if pred.source == "mock" else ""
            self.big_result_label.setText(f"{pred.display_name} ({pred.label}){suffix}")
            self.big_result_label.setStyleSheet("font-size: 24px; font-weight: bold; color: #1d3557; padding: 6px;")
        self.conf_bar.setValue(max(0, min(100, int(round(pred.confidence * 100)))))

        self.prob_pie.set_probabilities(pred.probs)

        t_str = datetime.fromtimestamp(pred.timestamp_ms / 1000.0).strftime("%H:%M:%S")
        row_idx = 0
        self.history_table.insertRow(row_idx)
        src_label = source_text or {"mock": "占位分类（非模型）", "pc": "真实模型（电脑端）", "stm32": "STM32 端"}.get(pred.source, pred.source)
        values = (t_str, f"{pred.display_name} / {pred.label}", f"{pred.confidence:.1%}", src_label)
        for col, val in enumerate(values):
            self.history_table.setItem(row_idx, col, QTableWidgetItem(val))
        while self.history_table.rowCount() > 200:
            self.history_table.removeRow(self.history_table.rowCount() - 1)
        self._update_mode_badge()

    def _on_connection_changed(self, connected: bool, desc: str) -> None:
        self._zero_byte_warned = False
        self.conn_status_label.setStyleSheet("")
        self.statusBar().setStyleSheet("")
        self.statusBar().clearMessage()
        if not connected:
            self._flush_raw_tail()
            self.link_stats_label.setText("实时数据：未连接串口")
        else:
            # 新连接开始时清掉上次残留的文件波形/旧时间原点/手动视角与暂停状态，确保实时曲线立即可见
            self.six_plot.clear()
            self._plot_paused = False
            self.pause_plot_btn.setText("暂停刷新显示")
            if not self.auto_follow_check.isChecked():
                self.auto_follow_check.setChecked(True)
            else:
                self.six_plot.auto_follow = True
            self.plot_info_label.setText("新串口连接已开始：显示实时波形（横轴从 0 开始，自动跟随最近窗口）")
        self.conn_status_label.setText(("已连接：" + desc) if connected else ("未连接" if desc == "未连接" else f"未连接（{desc}）"))
        self._sync_button_states()
        self._on_acquisition_changed(self.controller.is_acquiring)

    def _on_realtime_toggled(self, checked: bool) -> None:
        if checked:
            if not self.controller.is_connected:
                self.realtime_check.blockSignals(True)
                self.realtime_check.setChecked(False)
                self.realtime_check.blockSignals(False)
                self._append_log("请先点击“打开连接”连接真实串口，连接后实时识别会自动开启")
                return
            self.controller.start_acquisition()
        else:
            self.controller.stop_acquisition()

    def _on_acquisition_changed(self, acquiring: bool) -> None:
        if self.realtime_check.isChecked() != acquiring:
            self.realtime_check.blockSignals(True)
            self.realtime_check.setChecked(acquiring)
            self.realtime_check.blockSignals(False)
        self._update_mode_badge()

    def _on_parse_stats(self, total: int, errors: int, dropped: int, rate: float) -> None:
        self.link_stats_label.setText(f"{rate:.1f} Hz ｜ 样本 {total} ｜ 解析错误 {errors} ｜ 队列丢弃 {dropped}")

    def _sync_button_states(self) -> None:
        connected = self.controller.is_connected
        self.open_btn.setEnabled(not connected)
        self.close_conn_btn.setEnabled(connected)
        self.port_combo.setEnabled(not connected)
        self.refresh_ports_btn.setEnabled(not connected)
        self.baud_combo.setEnabled(not connected)
        self.encoding_combo.setEnabled(not connected)

    def _update_mode_badge(self) -> None:
        is_sim, text = self.controller.mode_badge()
        self.mode_badge.set_simulation(is_sim, text)

    def _on_diag_tick(self) -> None:
        now = time.monotonic()
        last_t, last_b, last_l = self._raw_stat_last
        dt = now - last_t
        if dt > 0:
            bps = (self._raw_stat_bytes - last_b) / dt
            lps = (self._raw_stat_lines - last_l) / dt
            self.raw_rate_label.setText(f"{bps:.0f} B/s | {lps:.0f} 行/s")
        self._raw_stat_last = (now, self._raw_stat_bytes, self._raw_stat_lines)
        self._check_zero_byte_warning()

    def _check_zero_byte_warning(self) -> None:
        c = self.controller
        if not c.is_connected:
            return
        if c.total_bytes_received > 0:
            if self._zero_byte_warned:
                self._zero_byte_warned = False
                self.statusBar().setStyleSheet("")
                self.conn_status_label.setStyleSheet("")
                self.conn_status_label.setText(f"已连接：正在接收字节（累计 {c.total_bytes_received} 字节）")
            return
        warn_ms = int(c.app_config.get("serial", {}).get("zero_byte_warn_ms", 5000))
        if not self._zero_byte_warned and c.connected_elapsed_s * 1000 >= warn_ms:
            self._zero_byte_warned = True
            msg = "串口已打开，但暂未收到目标板数据：请检查目标板供电、UART 交叉接线与固件是否已开始采集"
            self.conn_status_label.setText(msg)
            self.conn_status_label.setStyleSheet("background-color: #fff3cd; color: #856404; font-weight: bold;")
            self.statusBar().setStyleSheet("background-color: #fff3cd; color: #856404; font-weight: bold;")
            self.statusBar().showMessage(msg, 20000)
            self._append_log(msg)

    def _on_raw_bytes(self, data: bytes) -> None:
        self._raw_stat_bytes += len(data)
        self._raw_stat_lines += data.count(b"\n")
        self._raw_view_buf.extend(data)
        ts = time.strftime("%H:%M:%S")
        new_items: list[tuple[str, bytes]] = []
        while True:
            nl = self._raw_view_buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(self._raw_view_buf[:nl])
            del self._raw_view_buf[: nl + 1]
            if line.endswith(b"\r"):
                line = line[:-1]
            if line.strip():
                self._raw_line_cache.append((ts, line))
                new_items.append((ts, line))
        if len(self._raw_view_buf) > 8192:
            chunk = bytes(self._raw_view_buf[:4096])
            del self._raw_view_buf[:4096]
            self._raw_line_cache.append((ts, chunk))
            new_items.append((ts, chunk))
        for item_ts, item in new_items:
            text = self._format_raw_item(item, item_ts)
            if text is not None:
                self.raw_view_edit.appendPlainText(text)

    def _flush_raw_tail(self) -> None:
        if self._raw_view_buf.strip():
            tail = bytes(self._raw_view_buf)
            self._raw_view_buf.clear()
            ts = time.strftime("%H:%M:%S")
            self._raw_line_cache.append((ts, tail))
            text = self._format_raw_item(tail, ts)
            if text is not None:
                self.raw_view_edit.appendPlainText(text)
        self._raw_view_buf.clear()

    def _format_raw_item(self, raw_line: bytes, ts: str) -> str | None:
        enc = self.raw_encoding_combo.currentText()
        text = raw_line.decode(enc, errors="replace").strip()
        if self.raw_parsed_only_check.isChecked():
            if not text or not any(rx.fullmatch(text) is not None for rx in self._sample_res):
                return None
        if self.raw_mode_combo.currentText() == "HEX":
            return f"[{ts}] HEX: {raw_line.hex(' ').upper()}"
        return f"[{ts}] {text}"

    def _rebuild_raw_view(self, *_args) -> None:
        self.raw_view_edit.clear()
        for item_ts, item in self._raw_line_cache:
            text = self._format_raw_item(item, item_ts)
            if text is not None:
                self.raw_view_edit.appendPlainText(text)

    def _clear_raw_view(self) -> None:
        self._raw_view_buf.clear()
        self._raw_line_cache.clear()
        self.raw_view_edit.clear()
        self._raw_stat_bytes = 0
        self._raw_stat_lines = 0
        self._raw_stat_last = (time.monotonic(), 0, 0)

    def _refresh_waveform(self, force: bool = False) -> None:
        if self._plot_paused and not force:
            return
        t, vals = self.controller.get_plot_snapshot()
        if len(t) > 0:
            self.six_plot.update_data(
                t, vals, auto_follow=self.auto_follow_check.isChecked()
            )

    def _append_log(self, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_edit.appendPlainText(f"[{ts}] {message}")

    def closeEvent(self, event) -> None:
        if not self._closed:
            self._closed = True
            self._refresh_timer.stop()
            self._diag_timer.stop()
            if self._denoise_dialog is not None:
                self._denoise_dialog.close()
                self._denoise_dialog = None
            self.controller.shutdown()
        event.accept()
