from __future__ import annotations

import argparse
import sys

from PyQt5.QtWidgets import QApplication

from host.ui.login_window import LoginWindow
from host.ui.main_window import MainWindow


# TODO(IMPL/C): 配置 PyInstaller 单文件打包脚本与外部配置路径解析(避免打包后找不到 configs/classes.json) | 输入: 冻结版本 config 需求(随 exe 同目录 configs 或内嵌资源) | 输出: packaging.spec 或 build_exe.ps1 及 common/config.py 的路径解析 | 验收: 在未装 Python 的 Windows 10/11 机器上运行 exe，模拟模式登录、采集、波形与关闭均正常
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
