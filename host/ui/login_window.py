from __future__ import annotations

from PyQt5.QtCore import QPoint, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from common.config import load_app_config


class AuthService:
    """本地演示登录校验；仅限课设演示，正式使用需改密码哈希存储与防暴力破解。"""

    # TODO(IMPL/C): 将明文演示口令替换为加盐哈希存储、失败次数限制与本地凭据文件权限保护 | 输入: 指导老师对登录安全的要求 | 输出: AuthService.verify 及凭据存储模块 | 验收: 代码与配置中无明文密码，连续错误口令触发锁定或延时且正确口令可登录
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
        # 保留系统标题栏（天然支持拖动）并为标题栏/内部头部补充可拖动处理
        self.setWindowTitle("手势识别系统 - 登录")
        self.setMinimumSize(420, 300)

        layout = QVBoxLayout(self)
        self.header_label = QLabel("基于 STM32F429 与 MPU6050 的手势识别系统")
        self.header_label.setAlignment(Qt.AlignCenter)
        self.header_label.setStyleSheet("font-size: 17px; font-weight: bold; padding: 10px;")
        layout.addWidget(self.header_label)

        form = QFormLayout()
        self.username_edit = QLineEdit("admin")
        self.password_edit = QLineEdit()
        self.password_edit.setEchoMode(QLineEdit.Password)
        self.password_edit.setPlaceholderText("演示密码 123456")
        self.remember_check = QCheckBox("记住密码（仅本次运行内存中保存，演示用）")
        form.addRow("用户名：", self.username_edit)
        form.addRow("密码：", self.password_edit)
        form.addRow("", self.remember_check)
        layout.addLayout(form)

        self.tip_label = QLabel("课设演示账号：admin / 123456（仅限本地演示，非安全认证）")
        self.tip_label.setStyleSheet("color: #666;")
        self.tip_label.setAlignment(Qt.AlignCenter)
        self.tip_label.setWordWrap(True)
        layout.addWidget(self.tip_label)

        btn_row = QHBoxLayout()
        self.login_btn = QPushButton("登录")
        self.login_btn.setDefault(True)
        self.cancel_btn = QPushButton("退出")
        btn_row.addWidget(self.login_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

        self.login_btn.clicked.connect(self.try_login)
        self.password_edit.returnPressed.connect(self.try_login)
        self.cancel_btn.clicked.connect(self.close)
        self.header_label.mousePressEvent = self._header_press  # type: ignore[method-assign]
        self.header_label.mouseMoveEvent = self._header_move  # type: ignore[method-assign]

    def try_login(self) -> None:
        username = self.username_edit.text().strip()
        password = self.password_edit.text()
        if not self.auth_service.verify(username, password):
            self.tip_label.setText("用户名或密码错误（演示账号 admin / 123456）")
            self.tip_label.setStyleSheet("color: #c1121f; font-weight: bold;")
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

    def _header_press(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.globalPos() - self.frameGeometry().topLeft()

    def _header_move(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPos() - self._drag_offset)
