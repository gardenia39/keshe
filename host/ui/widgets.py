from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QRectF, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

CHANNEL_NAMES = ("ax", "ay", "az", "gx", "gy", "gz")
CHANNEL_COLORS = ("#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b")

MODE_BASELINE = "去基线偏移 (LSB)"
MODE_RAW = "原始数值 (LSB)"
MODE_ZSCORE = "归一化 (z-score)"
PLOT_MODES = (MODE_BASELINE, MODE_RAW, MODE_ZSCORE)


class SixChannelPlot(QWidget):
    """6 行独立纵轴 + 共享相对时间轴的波形显示。

    - X 零点固定在连接后首个样本（或清空后的首个新样本），历史点横坐标不随新数据滑动；
    - 所有 ViewBox 强制 xMin=0 且禁止鼠标改 Y 轴：滚轮只缩放时间轴，平移不会拖出负时间，波形不会被纵向放大截断；
    - auto_follow=True 时显示最近 window_s 秒；auto_follow=False 时绘制全部缓冲且保持用户当前视角不跳动。
    """

    manual_range_changed = pyqtSignal()

    def __init__(
        self,
        parent: QWidget | None = None,
        window_s: float = 20.0,
        mode: str = MODE_BASELINE,
    ) -> None:
        super().__init__(parent)
        self.window_s = max(1.0, float(window_s))
        self.mode = mode if mode in PLOT_MODES else MODE_BASELINE
        self.auto_follow = True
        self._origin_t_ms: float | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.plot_widget = QWidget()
        self.plot_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        rows_layout = QVBoxLayout(self.plot_widget)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(0)

        self._y_labels: list[QLabel] = []
        self._plot_widgets = []
        self._plot_items = []
        self._curves = []
        for row, (name, color) in enumerate(zip(CHANNEL_NAMES, CHANNEL_COLORS)):
            row_h = 36 if row < len(CHANNEL_NAMES) - 1 else 58
            row_wrap = QWidget()
            row_wrap.setFixedHeight(row_h)
            row_lay = QHBoxLayout(row_wrap)
            row_lay.setContentsMargins(0, 0, 0, 0)
            row_lay.setSpacing(4)

            # 数学坐标式标注：简短通道名横排放在 Y 轴左侧（独立 Qt 标签，绝不压刻度数字）
            lbl = QLabel(name)
            lbl.setFixedWidth(26)
            lbl.setAlignment(Qt.AlignRight | Qt.AlignTop)
            lbl.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 14px; padding-top: 4px;")
            row_lay.addWidget(lbl)

            pw = pg.PlotWidget()
            pw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            pw.setFixedHeight(row_h)
            pi = pw.getPlotItem()
            pi.hideButtons()
            pi.showGrid(x=False, y=True, alpha=0.2)
            pi.getAxis("left").setWidth(52)
            pi.setAutoVisible(y=True)
            vb = pi.getViewBox()
            vb.setDefaultPadding(0.15)
            vb.setLimits(xMin=0.0, minXRange=1.0)
            vb.setMouseEnabled(x=True, y=False)
            if row < len(CHANNEL_NAMES) - 1:
                pi.hideAxis("bottom")
            else:
                pi.setLabel("bottom", "相对时间", units="s")
            curve = pi.plot([], [], pen=pg.mkPen(color=color, width=1.6), name=name)

            row_lay.addWidget(pw, 1)
            rows_layout.addWidget(row_wrap)
            self._y_labels.append(lbl)
            self._plot_widgets.append(pw)
            self._plot_items.append(pi)
            self._curves.append(curve)

        first_pw = self._plot_widgets[0]
        for pw in self._plot_widgets[1:]:
            pw.setXLink(first_pw)
        for pi in self._plot_items:
            pi.getViewBox().sigRangeChangedManually.connect(self._emit_manual_range)

        layout.addWidget(self.plot_widget)

    def _emit_manual_range(self, *_args) -> None:
        self.manual_range_changed.emit()

    def set_mode(self, mode: str) -> None:
        if mode in PLOT_MODES and mode != self.mode:
            self.mode = mode

    def _transform_values(self, v: np.ndarray) -> np.ndarray:
        if self.mode == MODE_BASELINE:
            baseline = np.median(v, axis=1, keepdims=True)
            return v - baseline
        if self.mode == MODE_ZSCORE:
            mean = v.mean(axis=1, keepdims=True)
            std = v.std(axis=1, keepdims=True)
            std = np.where(std < 1e-9, 1.0, std)
            return (v - mean) / std
        return v

    def update_data(self, t_ms, values, auto_follow: bool | None = None) -> None:
        if t_ms is None or len(t_ms) == 0:
            return
        t = np.asarray(t_ms, dtype=np.float64)
        v = np.asarray(values, dtype=np.float64)
        if v.ndim != 2 or v.shape[0] != 6:
            return
        n = min(len(t), v.shape[1])
        if n <= 0:
            return
        t, v = t[:n], v[:, :n]

        follow = self.auto_follow if auto_follow is None else bool(auto_follow)
        if self._origin_t_ms is None:
            self._origin_t_ms = float(t[0])
        x_all = np.maximum(0.0, (t - self._origin_t_ms) / 1000.0)

        if follow:
            x_max_latest = float(x_all[-1])
            left = max(0.0, x_max_latest - self.window_s)
            start_idx = int(np.searchsorted(x_all, left, side="left"))
            if start_idx > 0 and start_idx < len(x_all):
                start_idx -= 1
            start_idx = min(start_idx, max(0, len(x_all) - 1))
            x_vis = x_all[start_idx:]
            v_vis = v[:, start_idx:]
        else:
            x_vis, v_vis = x_all, v

        y_disp = self._transform_values(v_vis)
        for i, curve in enumerate(self._curves):
            curve.setData(x_vis, y_disp[i])

        if follow:
            x_right = max(0.0, float(x_vis[-1]))
            if x_right <= self.window_s:
                rx_min, rx_max = 0.0, self.window_s
            else:
                rx_min, rx_max = x_right - self.window_s, x_right
            self._plot_items[0].getViewBox().setXRange(rx_min, rx_max, padding=0.0)
        for pi in self._plot_items:
            pi.getViewBox().enableAutoRange(pg.ViewBox.YAxis, enable=True)

    def clear(self) -> None:
        self._origin_t_ms = None
        for curve in self._curves:
            curve.setData([], [])
        self._plot_items[0].getViewBox().setXRange(0.0, self.window_s, padding=0.0)


PIE_COLORS = ("#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b")


class ProbabilityPieWidget(QWidget):
    """各类别 softmax 概率饼图：左侧饼图 + 右侧带色块的中文/英文图例与精确百分比，最高项加粗高亮。"""

    def __init__(self, labels: list[str], display_names: dict[str, str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.labels = list(labels)
        self.display_names = dict(display_names)
        self._probs: dict[str, float] = {lbl: 0.0 for lbl in self.labels}
        self.setMinimumHeight(215)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_probabilities(self, probs: dict[str, float] | None) -> None:
        p = probs or {}
        self._probs = {lbl: max(0.0, float(p.get(lbl, 0.0))) for lbl in self.labels}
        self.update()

    def get_probability(self, label: str) -> float:
        return float(self._probs.get(label, 0.0))

    def legend_texts(self) -> list[str]:
        return [f"{self.display_names.get(l, l)}  {self._probs.get(l, 0.0):.1%}" for l in self.labels]

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt 命名约定)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        try:
            w = float(self.width())
            h = float(self.height())
            side = max(60.0, min(h - 14.0, 195.0, w * 0.45))
            x0, y0 = 10.0, (h - side) / 2.0
            pie_rect = QRectF(x0, y0, side, side)

            vals = [self._probs.get(l, 0.0) for l in self.labels]
            total = sum(vals)
            best_idx = int(np.argmax(vals)) if vals and total > 0 else -1

            painter.setPen(QPen(QColor("#ffffff"), 1.5))
            if total <= 0:
                painter.setBrush(QColor("#e6e9ec"))
                painter.drawEllipse(pie_rect)
                painter.setPen(QColor("#7a858e"))
                painter.setFont(QFont("Microsoft YaHei", 10))
                painter.drawText(pie_rect, Qt.AlignCenter, "等待识别")
            else:
                start_angle = 90 * 16
                cx, cy, r = x0 + side / 2.0, y0 + side / 2.0, side / 2.0
                for i, v in enumerate(vals):
                    if v <= 0:
                        continue
                    span = int(round(16.0 * 360.0 * (v / total)))
                    color = QColor(PIE_COLORS[i % len(PIE_COLORS)])
                    painter.setBrush(color)
                    painter.drawPie(pie_rect, start_angle, span)

                    if v / total >= 0.07:
                        mid_deg = (start_angle + span / 2.0) / 16.0
                        rad = math.radians(mid_deg)
                        tx = cx + 0.62 * r * math.cos(rad)
                        ty = cy - 0.62 * r * math.sin(rad)
                        lbl_rect = QRectF(tx - 32, ty - 12, 64, 24)
                        painter.setPen(QColor("#ffffff"))
                        painter.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
                        painter.drawText(lbl_rect, Qt.AlignCenter, f"{vals[i]:.0%}")
                        painter.setPen(QPen(QColor("#ffffff"), 1.5))
                    start_angle += span

            lx = x0 + side + 20.0
            lw = max(80.0, w - lx - 10.0)
            row_h = side / max(1, len(self.labels))
            font = QFont("Microsoft YaHei", 10)
            for i, lbl in enumerate(self.labels):
                ry = y0 + i * row_h
                swatch = QRectF(lx, ry + row_h / 2.0 - 6, 12, 12)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(PIE_COLORS[i % len(PIE_COLORS)]))
                painter.drawRoundedRect(swatch, 2, 2)

                font.setBold(i == best_idx)
                painter.setFont(font)
                painter.setPen(QColor("#1d2d3a" if i == best_idx else "#333333"))
                name_rect = QRectF(lx + 20.0, ry, lw - 20.0, row_h)
                cn = self.display_names.get(lbl, lbl)
                painter.drawText(name_rect, Qt.AlignLeft | Qt.AlignVCenter, cn)
                pct_rect = QRectF(lx + 20.0, ry, lw - 24.0, row_h)
                painter.drawText(pct_rect, Qt.AlignRight | Qt.AlignVCenter, f"{vals[i]:.1%}")
        finally:
            painter.end()


class ModeBadge(QLabel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumHeight(36)
        self.set_simulation(True, "数据：未连接真实串口 ｜ 模型：未加载真实权重")

    def set_simulation(self, is_sim: bool, text: str) -> None:
        self.setText(text)
        if is_sim:
            self.setStyleSheet(
                "background-color: #ffb347; color: #4a1c00; font-weight: bold; "
                "font-size: 15px; padding: 6px; border: 2px solid #e06d00; border-radius: 4px;"
            )
        else:
            self.setStyleSheet(
                "background-color: #b7e4c7; color: #0b3d20; font-weight: bold; "
                "font-size: 15px; padding: 6px; border: 2px solid #2d6a4f; border-radius: 4px;"
            )
