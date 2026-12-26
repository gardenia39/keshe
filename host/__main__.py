from __future__ import annotations

import argparse
import sys

from PyQt5.QtWidgets import QApplication

from host.ui.login_window import LoginWindow
from host.ui.main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="基于 STM32F429 与 MPU6050 的手势识别系统上位机")
    parser.add_argument("--skip-login", action="store_true", help="跳过演示登录窗口直接进入主界面（调试用）")
    args = parser.parse_args(argv)

    app = QApplication(sys.argv[:1])
    app.setApplicationName("STM32 Gesture Recognition")
    if args.skip_login:
        win = MainWindow()
        win.show()
        return app.exec_()
    login = LoginWindow()
    login.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
