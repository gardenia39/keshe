from __future__ import annotations

import json
import sys


def _run_self_test(out_path: str) -> int:
    """供打包后的 exe 在无 Python 环境下自检：模型加载、离线推理、去噪弹窗绘图与校徽资源。"""
    import io
    import os

    os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from PyQt5.QtWidgets import QApplication

    from common.config import PROJECT_ROOT

    report: dict = {"project_root": str(PROJECT_ROOT)}
    app = QApplication([])

    lw = None
    dlg = None
    mw = None
    try:
        from host.ui.login_window import LoginWindow

        lw = LoginWindow()
        pm = lw.logo_label.pixmap()
        report["login_logo_loaded"] = bool(pm is not None and not pm.isNull())

        from runtime.classifier import TorchCNNClassifier

        clf = TorchCNNClassifier()
        report["model_version"] = clf.cfg.get("model_version")
        report["weights_exists"] = bool(clf.weights_path.is_file())

        from algorithm.dataset import load_csv_segment, make_sensor_samples, segment_file_samples

        csvs = sorted((PROJECT_ROOT / "data" / "raw").glob("*left_swipe*.csv"))
        csv_path = next((p for p in csvs if "S11_" in p.name), csvs[0]) if csvs else None
        report["bundled_csv_found"] = str(csv_path) if csv_path else None
        if csv_path is not None:
            arr, t_list = load_csv_segment(str(csv_path))
            segs, _ = segment_file_samples(make_sensor_samples(arr, t_list), clf.cfg, {"fallback_whole_trial": True})
            pred = clf.predict(clf.preprocessor.transform(segs[0]))
            report["offline_predict"] = {"label": pred.label, "confidence": round(pred.confidence, 4), "source": pred.source}

        from host.app_controller import AppController
        from host.ui.denoise_dialog import DenoiseVisualDialog

        ctrl = AppController()
        ctrl.classifier = clf
        dlg = DenoiseVisualDialog(ctrl, initial_csv=str(csv_path) if csv_path else "", parent=None)
        dlg.canvas.draw()
        buf = io.BytesIO()
        dlg.figure.savefig(buf, format="png", dpi=120)
        report["denoise_canvas_png_bytes"] = len(buf.getvalue())
        report["denoise_metrics_text"] = dlg.metrics_label.text()
        report["denoise_ok"] = len(buf.getvalue()) > 20000 and "相关系数" in dlg.metrics_label.text()
    except Exception as exc:
        import traceback

        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-3000:]
    finally:
        if dlg is not None:
            dlg.close()
        if lw is not None:
            lw.close()
        app.processEvents()

    required_ok = (
        report.get("login_logo_loaded") is True
        and report.get("weights_exists") is True
        and isinstance(report.get("offline_predict"), dict)
        and report["offline_predict"]["label"] == "left_swipe"
        and report.get("denoise_ok") is True
    )
    report["ok"] = required_ok
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return 0 if required_ok else 1


def main() -> int:
    if "--self-test" in sys.argv:
        idx = sys.argv.index("--self-test")
        if idx + 1 < len(sys.argv):
            out = sys.argv[idx + 1]
        else:
            out = "self_test_result.json"
        return _run_self_test(out)
    from host.__main__ import main as host_main

    return host_main()


if __name__ == "__main__":
    raise SystemExit(main())
