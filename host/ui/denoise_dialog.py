from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from matplotlib import rcParams
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from algorithm.preprocessing import Preprocessor, compute_denoise_metrics
from common.config import PROJECT_ROOT

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

CHANNEL_NAMES = ["ax", "ay", "az", "gx", "gy", "gz"]
CHANNEL_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

SCOPE_OPTIONS = [
    ("加速度 (ax, ay, az)", [0, 1, 2]),
    ("陀螺仪 (gx, gy, gz)", [3, 4, 5]),
    ("全部 6 通道", [0, 1, 2, 3, 4, 5]),
    ("仅 ax", [0]),
    ("仅 ay", [1]),
    ("仅 az", [2]),
    ("仅 gx", [3]),
    ("仅 gy", [4]),
    ("仅 gz", [5]),
]


class DenoiseVisualDialog(QDialog):
    """原始信号与去噪信号对比可视化：复用模型同款 Preprocessor 滤波链路，仅作展示不修改模型配置。"""

    def __init__(self, controller, initial_csv: str = "", parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.setWindowTitle("滤波去噪效果可视化（原始信号 vs 去噪信号）")
        self.resize(1120, 820)
        self.setModal(False)

        model_cfg = dict(getattr(controller.classifier, "cfg", {}) or {})
        self.default_median = int(model_cfg.get("median_kernel_size", 3) or 0)
        self.default_cutoff = float(model_cfg.get("lowpass_cutoff_hz", 10.0) or 10.0)
        self.lowpass_order = int(model_cfg.get("lowpass_order", 2) or 2)

        self._raw6: np.ndarray | None = None
        self._fs = float(model_cfg.get("sample_rate", 37.84) or 37.84)
        self._source_desc = ""

        self._build_ui(initial_csv)
        self.reload_data()

    def _build_ui(self, initial_csv: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        row1 = QHBoxLayout()
        self.source_combo = QComboBox()
        self.source_combo.addItems(["离线 CSV 文件", "当前串口实时缓存"])
        self.file_combo = QComboBox()
        self.file_combo.setMinimumWidth(280)
        raw_dir = PROJECT_ROOT / "data" / "raw"
        csvs = sorted(raw_dir.glob("*.csv")) if raw_dir.is_dir() else []
        paths = [str(p) for p in csvs]
        if initial_csv and initial_csv not in paths:
            paths.insert(0, initial_csv)
        for p in paths:
            self.file_combo.addItem(Path(p).name, userData=p)
        if initial_csv:
            idx = self.file_combo.findData(initial_csv)
            if idx >= 0:
                self.file_combo.setCurrentIndex(idx)
        self.browse_btn = QPushButton("浏览 CSV...")
        self.reload_btn = QPushButton("重新读取数据")
        row1.addWidget(QLabel("数据源："))
        row1.addWidget(self.source_combo)
        row1.addSpacing(8)
        row1.addWidget(self.file_combo, 1)
        row1.addWidget(self.browse_btn)
        row1.addWidget(self.reload_btn)
        root.addLayout(row1)

        row2 = QHBoxLayout()
        self.scope_combo = QComboBox()
        for label, cols in SCOPE_OPTIONS:
            self.scope_combo.addItem(label, userData=cols)

        self.layout_combo = QComboBox()
        self.layout_combo.addItem("分通道子图对比", userData="subplot")
        self.layout_combo.addItem("合并叠加对比（单图）", userData="overlay")

        self.median_combo = QComboBox()
        self.median_combo.addItem("3 点", userData=3)
        self.median_combo.addItem("5 点", userData=5)
        self.median_combo.addItem("关闭", userData=0)
        if self.default_median == 5:
            self.median_combo.setCurrentIndex(1)
        elif self.default_median == 0:
            self.median_combo.setCurrentIndex(2)
        else:
            self.median_combo.setCurrentIndex(0)

        self.lowpass_check = QCheckBox("低通截止：")
        self.lowpass_check.setChecked(True)
        self.cutoff_spin = QDoubleSpinBox()
        self.cutoff_spin.setRange(1.0, 17.5)
        self.cutoff_spin.setDecimals(1)
        self.cutoff_spin.setSingleStep(0.5)
        self.cutoff_spin.setValue(min(17.5, self.default_cutoff))
        self.cutoff_spin.setSuffix(" Hz")

        self.baseline_check = QCheckBox("去基线偏移显示")
        self.baseline_check.setToolTip("勾选：两条曲线同时减去原始均值（与模型去基线逻辑一致），聚焦波形起伏；不勾：显示原始 LSB 数值")
        self.reset_param_btn = QPushButton("恢复模型参数")

        row2.addWidget(QLabel("通道："))
        row2.addWidget(self.scope_combo)
        row2.addWidget(self.layout_combo)
        row2.addSpacing(6)
        row2.addWidget(QLabel("中值滤波："))
        row2.addWidget(self.median_combo)
        row2.addWidget(self.lowpass_check)
        row2.addWidget(self.cutoff_spin)
        row2.addWidget(self.baseline_check)
        row2.addStretch(1)
        root.addLayout(row2)

        row3 = QHBoxLayout()
        self.save_btn = QPushButton("导出对比图 PNG")
        self.save_btn.setStyleSheet("font-weight: bold; padding: 4px 12px;")
        self.export_label = QLabel("提示：分通道子图最清晰；合并叠加对应课件同款单图叠加样式。参数仅作用于预览，不修改模型配置。")
        self.export_label.setStyleSheet("color: #555555; font-size: 12px;")
        self.export_label.setWordWrap(True)
        row3.addWidget(self.save_btn)
        row3.addWidget(self.export_label, 1)
        root.addLayout(row3)

        self.figure = Figure(figsize=(9, 6), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        root.addWidget(self.toolbar)
        root.addWidget(self.canvas, 1)

        self.metrics_label = QLabel("")
        self.metrics_label.setWordWrap(True)
        self.metrics_label.setStyleSheet(
            "color: #1d3557; background: #eef3f8; border: 1px solid #d3dee8; border-radius: 4px; padding: 6px; font-size: 12px;"
        )
        root.addWidget(self.metrics_label)

        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.file_combo.currentIndexChanged.connect(self._on_file_changed)
        self.browse_btn.clicked.connect(self._on_browse)
        self.reload_btn.clicked.connect(self.reload_data)
        self.scope_combo.currentIndexChanged.connect(self.refresh_plot)
        self.layout_combo.currentIndexChanged.connect(self.refresh_plot)
        self.median_combo.currentIndexChanged.connect(self.refresh_plot)
        self.lowpass_check.toggled.connect(self.cutoff_spin.setEnabled)
        self.lowpass_check.toggled.connect(self.refresh_plot)
        self.cutoff_spin.valueChanged.connect(self.refresh_plot)
        self.baseline_check.toggled.connect(self.refresh_plot)
        self.reset_param_btn.clicked.connect(self._on_reset_params)
        self.save_btn.clicked.connect(self._on_export_png)

        self._on_source_changed()

    def _on_source_changed(self) -> None:
        is_csv = self.source_combo.currentIndex() == 0
        self.file_combo.setEnabled(is_csv)
        self.browse_btn.setEnabled(is_csv)
        self.reload_data()

    def _on_file_changed(self, *_args) -> None:
        if self.source_combo.currentIndex() == 0:
            self.reload_data()

    def _on_browse(self) -> None:
        default_dir = str(PROJECT_ROOT / "data" / "raw")
        path, _ = QFileDialog.getOpenFileName(self, "选择要查看去噪效果的 CSV", default_dir, "CSV 文件 (*.csv)")
        if not path:
            return
        self.set_csv_path(path)

    def set_csv_path(self, path: str) -> None:
        path = str(path)
        idx = self.file_combo.findData(path)
        if idx < 0:
            self.file_combo.insertItem(0, Path(path).name, userData=path)
            idx = 0
        self.source_combo.blockSignals(True)
        self.source_combo.setCurrentIndex(0)
        self.source_combo.blockSignals(False)
        self.file_combo.blockSignals(True)
        self.file_combo.setCurrentIndex(idx)
        self.file_combo.blockSignals(False)
        self.file_combo.setEnabled(True)
        self.browse_btn.setEnabled(True)
        self.reload_data()

    def _on_reset_params(self) -> None:
        med_idx = 0 if self.default_median == 3 else (1 if self.default_median == 5 else 2)
        self.median_combo.setCurrentIndex(med_idx)
        self.lowpass_check.blockSignals(True)
        self.cutoff_spin.blockSignals(True)
        self.lowpass_check.setChecked(self.default_cutoff > 0)
        self.cutoff_spin.setValue(min(self.cutoff_spin.maximum(), self.default_cutoff))
        self.cutoff_spin.blockSignals(False)
        self.lowpass_check.blockSignals(False)
        self.cutoff_spin.setEnabled(self.lowpass_check.isChecked())
        self.refresh_plot()

    def reload_data(self) -> None:
        if self.source_combo.currentIndex() == 0:
            p = self.file_combo.currentData()
            if not p:
                self.metrics_label.setText("未找到可用的 CSV 文件，请点击“浏览 CSV...”手动选择。")
                self._raw6 = None
                return
            try:
                from algorithm.dataset import load_csv_segment

                arr, t_list = load_csv_segment(str(p))
            except Exception as exc:
                self._raw6 = None
                self.metrics_label.setText(f"CSV 读取失败：{exc}")
                return
            self._raw6 = np.asarray(arr[:, :6], dtype=np.float64)
            self._source_desc = Path(str(p)).name
            self._fs = self._estimate_fs(np.asarray(t_list, dtype=np.float64), fallback=self._fs)
        else:
            t, vals = self.controller.get_plot_snapshot()
            if len(t) < 10:
                self._raw6 = None
                self.metrics_label.setText("当前串口缓存样本不足（需至少 10 个样本），请先打开串口接收一段数据后点击“重新读取数据”。")
                self.canvas.draw()
                return
            t = np.asarray(t, dtype=np.float64)
            vals = np.asarray(vals, dtype=np.float64)
            take = min(200, len(t))
            t = t[-take:]
            vals = vals[:, -take:]
            self._raw6 = vals[:6].T
            self._source_desc = f"串口实时缓存最近 {take} 个样本"
            self._fs = self._estimate_fs(t, fallback=self._fs)

        max_cut = max(1.0, round(self._fs / 2.0 - 0.3, 1))
        self.cutoff_spin.blockSignals(True)
        self.cutoff_spin.setMaximum(min(17.5, max_cut) if self._fs < 36.0 else max_cut)
        if self.cutoff_spin.value() >= self._fs / 2.0:
            self.cutoff_spin.setValue(max(1.0, round(self._fs / 2.0 - 0.5, 1)))
        self.cutoff_spin.blockSignals(False)
        self.refresh_plot()

    @staticmethod
    def _estimate_fs(t_ms: np.ndarray, fallback: float) -> float:
        if len(t_ms) < 3:
            return float(fallback)
        diffs = np.diff(t_ms)
        diffs = diffs[diffs > 0.1]
        if len(diffs) == 0:
            return float(fallback)
        med_ms = float(np.median(diffs))
        if not (10.0 <= med_ms <= 1000.0):
            return float(fallback)
        return 1000.0 / med_ms

    def refresh_plot(self) -> None:
        if self._raw6 is None or len(self._raw6) < 4:
            return
        raw = self._raw6
        med_k = int(self.median_combo.currentData())
        cutoff = float(self.cutoff_spin.value()) if self.lowpass_check.isChecked() else None
        cols = list(self.scope_combo.currentData())
        mode = str(self.layout_combo.currentData())

        pre = Preprocessor(
            in_channels=6,
            seq_len=128,
            sample_rate=self._fs,
            lowpass_cutoff_hz=cutoff,
            remove_baseline=False,
            lowpass_order=self.lowpass_order,
            median_kernel_size=med_k,
        )
        try:
            filt = pre.denoise_raw(raw)
        except Exception as exc:
            self.metrics_label.setText(f"滤波计算失败：{exc}")
            return
        m = compute_denoise_metrics(raw, filt, self._fs, cutoff)

        x = np.arange(raw.shape[0])
        mean0 = raw.mean(axis=0)
        raw_show = raw - mean0 if self.baseline_check.isChecked() else raw
        filt_show = filt - mean0 if self.baseline_check.isChecked() else filt
        ylabel = "去基线偏移 (LSB)" if self.baseline_check.isChecked() else "数值 (LSB)"

        self.figure.clear()
        if mode == "subplot":
            axes = self.figure.subplots(len(cols), 1, sharex=True)
            if len(cols) == 1:
                axes = [axes]
            for ax_plot, col in zip(axes, cols):
                ax_plot.plot(x, raw_show[:, col], linestyle="--", linewidth=1.1, alpha=0.7, color=CHANNEL_COLORS[col], label=f"{CHANNEL_NAMES[col]} 原始数据")
                ax_plot.plot(x, filt_show[:, col], linestyle="-", linewidth=1.8, color=CHANNEL_COLORS[col], label=f"{CHANNEL_NAMES[col]} 去噪后")
                ax_plot.set_title(f"{CHANNEL_NAMES[col]} Raw vs Filtered Data", fontsize=10)
                ax_plot.set_ylabel(f"{CHANNEL_NAMES[col]}\n(LSB)", fontsize=9)
                ax_plot.grid(True, alpha=0.3, linestyle=":")
                ax_plot.legend(loc="upper right", fontsize=8, ncol=2)
            axes[-1].set_xlabel("样本序号 (Sample Index)", fontsize=10)
            self.figure.suptitle("滤波去噪效果对比（中值滤波 + Butterworth 零相位低通）", fontsize=12, fontweight="bold")
            self.figure.tight_layout(rect=[0, 0, 1, 0.97])
        else:
            ax_plot = self.figure.add_subplot(111)
            for col in cols:
                ax_plot.plot(x, raw_show[:, col], linestyle="--", linewidth=1.1, alpha=0.55, color=CHANNEL_COLORS[col], label=f"{CHANNEL_NAMES[col]} 原始数据")
                ax_plot.plot(x, filt_show[:, col], linestyle="-", linewidth=1.8, color=CHANNEL_COLORS[col], label=f"{CHANNEL_NAMES[col]} 去噪后")
            ax_plot.set_title("去噪效果对比（虚线：原始数据，实线：去噪后）", fontsize=11, fontweight="bold")
            ax_plot.set_xlabel("样本序号 (Sample Index)", fontsize=10)
            ax_plot.set_ylabel(ylabel, fontsize=10)
            ax_plot.grid(True, alpha=0.3, linestyle=":")
            ax_plot.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
            self.figure.subplots_adjust(left=0.08, right=0.84, top=0.93, bottom=0.09)

        self.canvas.draw()

        hf_txt = f"{m['hf_reduction']:.1%}" if (m["hf_reduction"] is not None and cutoff is not None) else "—"
        rough_txt = f"{m['roughness_reduction']:.1%}" if m["roughness_reduction"] is not None else "—"
        lp_txt = f"Butterworth 低通 {cutoff:.1f} Hz（{self.lowpass_order} 阶零相位）" if cutoff is not None else "低通关闭"
        med_txt = f"中值 {med_k} 点" if med_k >= 3 else "中值关闭"
        self.metrics_label.setText(
            f"数据源：{self._source_desc} ｜ 样本 {raw.shape[0]} 个 ｜ 采样率 {self._fs:.2f} Hz ｜ 当前去噪：{med_txt} + {lp_txt}\n"
            f"去噪效果指标：截止频率以上高频能量抑制 {hf_txt} ｜ 毛刺/抖动平滑度（一阶差分下降 {rough_txt}） ｜ "
            f"波形相关系数 {m['corr']:.3f} ｜ 主波峰时间偏移 {m['lag_ms']:+.1f} ms（零相位滤波应接近 0）"
        )

    def _on_export_png(self) -> None:
        if self._raw6 is None:
            QMessageBox.warning(self, "无数据", "当前还没有可导出的对比图数据。")
            return
        ts = time.strftime("%Y%m%d_%H%M%S")
        default_dir = Path.home() / "Desktop"
        if not default_dir.is_dir():
            default_dir = Path.home()
        path, _ = QFileDialog.getSaveFileName(self, "保存去噪效果对比图", str(default_dir / f"denoise_compare_{ts}.png"), "PNG 图片 (*.png)")
        if not path:
            return
        try:
            self.figure.savefig(path, dpi=200, facecolor="white")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", f"保存 PNG 失败：{exc}")
            return
        self.export_label.setText(f"已导出高清图片（200 dpi）：{path}")
        self.export_label.setStyleSheet("color: #1b5e20; font-size: 12px; font-weight: bold;")
        self.export_label.setToolTip(path)
