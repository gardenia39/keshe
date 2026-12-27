from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ConfigError

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    PROJECT_ROOT = Path(sys._MEIPASS)  # type: ignore[attr-defined]
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass(frozen=True)
class ClassRegistry:
    labels: list[str]
    display_names: dict[str, str]
    label_to_id: dict[str, int]
    id_to_label: dict[int, str]

    @property
    def num_classes(self) -> int:
        return len(self.labels)

    def display_name_for(self, label: str) -> str:
        if label in self.display_names:
            return self.display_names[label]
        return label


def load_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / p
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError as exc:
        raise ConfigError(f"配置文件不存在: {p}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置文件 JSON 格式错误: {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是 JSON 对象: {p}")
    return data


def load_classes(path: str | Path | None = None) -> ClassRegistry:
    cfg_path = Path(path) if path else CONFIG_DIR / "classes.json"
    data = load_json(cfg_path)
    raw_classes = data.get("classes")
    if not isinstance(raw_classes, list) or not raw_classes:
        raise ConfigError("classes.json 必须包含非空 classes 列表")
    ordered = sorted(raw_classes, key=lambda item: int(item["id"]))
    labels = [str(item["label"]) for item in ordered]
    ids = [int(item["id"]) for item in ordered]
    if len(set(labels)) != len(labels) or len(set(ids)) != len(ids):
        raise ConfigError("classes.json 中类别 label 或 id 存在重复")
    return ClassRegistry(
        labels=labels,
        display_names={str(item["label"]): str(item["display_name"]) for item in ordered},
        label_to_id={str(item["label"]): int(item["id"]) for item in ordered},
        id_to_label={int(item["id"]): str(item["label"]) for item in ordered},
    )


def load_app_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_json(Path(path) if path else CONFIG_DIR / "app_config.json")


def load_model_config(path: str | Path | None = None) -> dict[str, Any]:
    if path is not None:
        return load_json(path)
    active = CONFIG_DIR / "model_config.json"
    return load_json(active if active.exists() else CONFIG_DIR / "model_config.example.json")
