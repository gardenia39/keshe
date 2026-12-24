import csv
import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("torch")
pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication

from algorithm.models import build_cnn_model
from common.config import load_classes
from host.app_controller import AppController
from host.ui.main_window import MainWindow


def _prepare_fake_weights(tmp_path):
    # 仅为测试“模型加载/界面热切换/推理接口”而保存的随机初始化权重，不用于任何精度声明
    import torch

    cfg = {
        "model_version": "test_random_init",
        "in_channels": 8,
        "seq_len": 16,
        "num_classes": 6,
        "sample_rate": 10,
        "mean": [0.0] * 8,
        "std": [100.0] * 8,
        "confidence_threshold": 0.6,
        "cooldown_ms": 500,
        "dropout": 0.3,
        "class_labels": load_classes().labels,
        "segmenter": {
            "energy_threshold": 100.0,
            "min_duration_ms": 50,
            "max_duration_ms": 5000,
            "silence_ms": 300,
            "cooldown_ms": 100,
            "baseline_alpha": 0.05,
        },
    }
    torch.manual_seed(0)
    model = build_cnn_model(cfg)
    weights_path = tmp_path / "fake_trained.pt"
    torch.save(model.state_dict(), weights_path)
    cfg["weights_path"] = str(weights_path.resolve())
    cfg_file = tmp_path / "model_config.json"
    cfg_file.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg_file, weights_path


def _make_csv(tmp_path, n=45):
    csv_path = tmp_path / "trial.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz", "temp"])
        for i in range(n):
            amp = 0 if i < 5 or i > 38 else 4000
            w.writerow([i * 106, amp, amp / 2, 16000 - amp / 3, amp // 20, -amp // 30, 10, ""])
    return str(csv_path)


def test_main_window_autoloads_real_model_and_hot_reload(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    cfg_file, weights_path = _prepare_fake_weights(tmp_path)
    monkeypatch.setattr("host.app_controller.ACTIVE_MODEL_CONFIG_FILE", cfg_file)

    win = MainWindow(controller=AppController())
    try:
        assert not win.controller.is_mock_classifier
        assert "已加载真实模型" in win.model_status_label.text()
        assert "真实模型" in win.mode_badge.text()

        pred = win.controller.recognize_file(_make_csv(tmp_path))
        assert pred is not None and pred.source == "pc"
        assert "离线文件识别完成" in win.offline_result_label.text()
        win.close()
        app.processEvents()
    finally:
        try:
            win.close()
        except Exception:
            pass


def test_bad_config_keeps_mock_then_button_hotloads(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    cfg_file, weights_path = _prepare_fake_weights(tmp_path)
    bad_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    bad_cfg["weights_path"] = str(tmp_path / "missing_weights.pt")
    bad_path = tmp_path / "bad_model_config.json"
    bad_path.write_text(json.dumps(bad_cfg, ensure_ascii=False), encoding="utf-8")

    # 首次启动配置指向不存在权重 -> 不崩溃、保持 Mock 并给出原因
    monkeypatch.setattr("host.app_controller.ACTIVE_MODEL_CONFIG_FILE", bad_path)
    win = MainWindow(controller=AppController())
    try:
        assert win.controller.is_mock_classifier
        assert "未加载成功" in win.model_status_label.text()

        # 把正确的 model_config.json 放回原活动位置（测试内通过改写被指向文件内容模拟），点击按钮热加载成功
        bad_path.write_text(cfg_file.read_text(encoding="utf-8"), encoding="utf-8")
        win.load_model_btn.click()
        assert not win.controller.is_mock_classifier
        assert "已加载真实模型" in win.model_status_label.text()
        assert "fff3cd" not in win.model_status_label.styleSheet()
    finally:
        win.close()
        app.processEvents()
