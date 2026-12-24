from __future__ import annotations

import time
from typing import Callable

from common.types import Prediction

# TODO(IMPL/D): 实现外部 PPT 翻页/键盘交互动作并增加显式安全确认与窗口焦点检查 | 输入: 老师认可的交互动作清单与允许的按键库(如 pynput) | 输出: InteractionController._execute_action 与 requirements 说明 | 验收: 默认 enabled=False 时绝不发送按键；启用后仅白名单标签在冷却期外触发且日志可追溯

DEFAULT_MAPPING = {
    "left_swipe": "prev_slide",
    "right_swipe": "next_slide",
    "up_swipe": "volume_up_placeholder",
    "down_swipe": "volume_down_placeholder",
    "circle_cw": "start_slideshow_placeholder",
}


class InteractionController:
    """手势触发外部交互的安全框架；默认 enabled=False，未实现前只产出提示日志，不碰键盘鼠标。"""

    def __init__(
        self,
        mapping: dict[str, str] | None = None,
        enabled: bool = False,
        cooldown_ms: int = 2000,
        require_confirmation: bool = True,
        on_notify: Callable[[str], None] | None = None,
    ) -> None:
        self.mapping = dict(mapping or DEFAULT_MAPPING)
        self.enabled = bool(enabled)
        self.cooldown_ms = int(cooldown_ms)
        self.require_confirmation = bool(require_confirmation)
        self.on_notify = on_notify
        self._last_action_ms: dict[str, int] = {}
        self.notifications: list[str] = []

    def handle_prediction(self, pred: Prediction, confirmed: bool = False) -> str:
        if pred.label not in self.mapping:
            return ""
        now_ms = int(time.monotonic() * 1000)
        last_ms = self._last_action_ms.get(pred.label)
        if last_ms is not None and now_ms - last_ms < self.cooldown_ms:
            msg = f"交互冷却中，已忽略手势 {pred.label} -> {self.mapping[pred.label]}"
            return self._notify(msg)

        if not self.enabled:
            msg = f"[交互未启用] 识别到 {pred.display_name}({pred.label})，拟映射动作 {self.mapping[pred.label]}（未执行任何外部控制）"
            return self._notify(msg)

        if self.require_confirmation and not confirmed:
            msg = f"[待安全确认] 手势 {pred.label} 请求执行 {self.mapping[pred.label]}，当前未确认，不执行"
            return self._notify(msg)

        msg = self._execute_action(self.mapping[pred.label])
        self._last_action_ms[pred.label] = now_ms
        return self._notify(msg)

    def _execute_action(self, action: str) -> str:
        # 故意不引入 pyautogui/pynput，未实现前绝不擅自控制电脑键盘鼠标。
        return f"[模拟动作占位] 外部动作 {action} 尚未接入真实按键库，仅记录日志（见本文件顶部 IMPL/D 待办）"

    def _notify(self, message: str) -> str:
        self.notifications.append(message)
        if self.on_notify:
            self.on_notify(message)
        return message
