from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QPoint, Qt, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from common.config import load_app_config

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "school_logo.png"


class AuthService:
    """本地演示登录校验；仅限课设演示，正式使用需改密码哈希存储与防暴力破解。"""

    def __init__(self, users: dict[str, str] | None = None) -> None:
        ui_cfg = load_app_config().get("ui", {})
        self.users = users or {
            str(ui_cfg.get("default_username", "admin")): str(ui_cfg.get("default_password", "123456"))
        }

    def verify(self, username: str, password: str) -> bool:
        return self.users.get(username.strip()) == password


class LoginWindow(QWidget):
    login_succeeded = pyqtSignal()

    def __init__(self, auth_service: AuthService | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.auth_service = auth_service or AuthService()
        self.main_window = None
        self._drag_offset: QPoint | None = None
        self._session_saved = None

        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.setWindowTitle("程序设计与算法训练 - 登录")
        self.setFixedSize(920, 700)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(
            "LoginWindow { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1495e8, stop:0.5 #1eabf5, stop:1 #0c82e3); }"
        )
        if LOGO_PATH.is_file():
            self.setWindowIcon(QIcon(str(LOGO_PATH)))

        self._build_ui()

        self.login_btn.clicked.connect(self.try_login)
        self.password_edit.returnPressed.connect(self.try_login)
        self.username_edit.returnPressed.connect(lambda: self.password_edit.setFocus())
        self.min_btn.clicked.connect(self.showMinimized)
        self.close_btn.clicked.connect(self.close)

    def _build_ui(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(26, 44, 26, 32)
        outer.setSpacing(0)

        card = QWidget(self)
        card.setAttribute(Qt.WA_StyledBackground, True)
        card.setStyleSheet("background-color: #ffffff; border-radius: 38px;")
        outer.addWidget(card)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(46, 18, 50, 28)
        card_layout.setSpacing(0)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.addStretch(1)
        btn_style = (
            "QPushButton { border: none; background: transparent; color: #333333; font-size: 22px; padding: 2px 10px; }"
            "QPushButton:hover { background-color: #f0f0f0; border-radius: 6px; color: #000000; }"
        )
        self.min_btn = QPushButton("—")
        self.min_btn.setStyleSheet(btn_style)
        self.min_btn.setFixedSize(36, 32)
        self.min_btn.setCursor(Qt.PointingHandCursor)
        self.min_btn.setToolTip("最小化")
        self.close_btn = QPushButton("×")
        self.close_btn.setStyleSheet(btn_style)
        self.close_btn.setFixedSize(36, 32)
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.setToolTip("关闭")
        self.cancel_btn = self.close_btn
        top_row.addWidget(self.min_btn)
        top_row.addSpacing(10)
        top_row.addWidget(self.close_btn)
        card_layout.addLayout(top_row)

        body = QHBoxLayout()
        body.setContentsMargins(16, 0, 10, 0)
        body.setSpacing(36)
        card_layout.addLayout(body, 1)

        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.addStretch(3)
        self.logo_label = QLabel()
        self.logo_label.setAlignment(Qt.AlignCenter)
        self.logo_label.setFixedSize(236, 236)
        if LOGO_PATH.is_file():
            pm = QPixmap(str(LOGO_PATH)).scaled(228, 228, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.logo_label.setPixmap(pm)
        left_col.addWidget(self.logo_label, 0, Qt.AlignCenter)
        left_col.addSpacing(58)
        self.title_label = QLabel("程序设计与算法训练")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet(
            'font-family: "SimSun", "宋体", "Microsoft YaHei"; font-size: 23px; font-weight: bold; color: #111111;'
        )
        left_col.addWidget(self.title_label, 0, Qt.AlignCenter)
        left_col.addStretch(2)
        body.addLayout(left_col, 1)

        right_col = QVBoxLayout()
        right_col.setContentsMargins(10, 0, 0, 0)
        right_col.setSpacing(0)
        right_col.addStretch(2)

        self.welcome_label = QLabel("欢迎登录")
        self.welcome_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.welcome_label.setStyleSheet('font-family: "Microsoft YaHei", "SimHei"; font-size: 36px; font-weight: normal; color: #111111;')
        self.header_label = self.welcome_label
        right_col.addWidget(self.welcome_label)
        right_col.addSpacing(24)

        form_width = 300
        form_wrap = QWidget()
        form_wrap.setFixedWidth(form_width)
        form_col = QVBoxLayout(form_wrap)
        form_col.setContentsMargins(0, 0, 0, 0)
        form_col.setSpacing(0)

        input_style = (
            "QLineEdit { border: none; border-bottom: 2px solid #222222; border-radius: 0px; "
            "background: transparent; font-size: 16px; color: #111111; padding: 4px 2px; }"
            "QLineEdit:focus { border-bottom: 2px solid #159be8; }"
        )
        label_style = "color: #999999; font-size: 16px; border: none; background: transparent;"

        acc_label = QLabel("账户：")
        acc_label.setStyleSheet(label_style)
        form_col.addWidget(acc_label)
        form_col.addSpacing(4)
        self.username_edit = QLineEdit("admin")
        self.username_edit.setStyleSheet(input_style)
        self.username_edit.setFixedHeight(38)
        self.username_edit.setPlaceholderText("请输入账号")
        self.username_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        form_col.addWidget(self.username_edit)

        form_col.addSpacing(22)
        pwd_label = QLabel("密码:")
        pwd_label.setStyleSheet(label_style)
        form_col.addWidget(pwd_label)
        form_col.addSpacing(4)
        self.password_edit = QLineEdit()
        self.password_edit.setStyleSheet(input_style)
        self.password_edit.setFixedHeight(38)
        self.password_edit.setEchoMode(QLineEdit.Password)
        self.password_edit.setPlaceholderText("请输入密码")
        self.password_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        form_col.addWidget(self.password_edit)

        form_col.addSpacing(10)
        self.remember_check = QCheckBox("记住")
        self.remember_check.setStyleSheet("color: #333333; font-size: 14px; border: none; background: transparent; spacing: 6px;")
        form_col.addWidget(self.remember_check)
        form_col.addSpacing(26)

        self.login_btn = QPushButton("登录")
        self.login_btn.setDefault(True)
        self.login_btn.setCursor(Qt.PointingHandCursor)
        self.login_btn.setFixedSize(248, 56)
        self.login_btn.setStyleSheet(
            "QPushButton { background-color: #baf6f6; color: #1b2cb5; font-size: 21px; font-weight: bold; "
            "border: 2px solid #222222; border-radius: 15px; }"
            "QPushButton:hover { background-color: #a6f1f1; }"
            "QPushButton:pressed { background-color: #92e8e8; }"
        )
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.addStretch(1)
        btn_row.addWidget(self.login_btn)
        btn_row.addStretch(1)
        form_col.addLayout(btn_row)

        form_col.addSpacing(12)
        self.tip_label = QLabel("演示账号：admin  /  123456")
        self.tip_label.setAlignment(Qt.AlignCenter)
        self.tip_label.setWordWrap(True)
        self.tip_label.setStyleSheet("color: #a0a0a0; font-size: 12px; border: none; background: transparent;")
        form_col.addWidget(self.tip_label)

        right_col.addWidget(form_wrap, 0, Qt.AlignLeft)
        right_col.addStretch(3)
        body.addLayout(right_col, 1)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPos() - self._drag_offset)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def try_login(self) -> None:
        username = self.username_edit.text().strip()
        password = self.password_edit.text()
        if not self.auth_service.verify(username, password):
            self.tip_label.setText("用户名或密码错误（演示账号 admin / 123456）")
            self.tip_label.setStyleSheet("color: #c1121f; font-size: 12px; font-weight: bold; border: none; background: transparent;")
            return
        if self.remember_check.isChecked():
            self._session_saved = (username, password)
        else:
            self._session_saved = None

        from host.ui.main_window import MainWindow

        self.main_window = MainWindow()
        self.main_window.show()
        self.login_succeeded.emit()
        self.hide()
