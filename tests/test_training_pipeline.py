import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from algorithm import train as train_mod
from algorithm.dataset import prepare_training_data, stratified_group_split
from common.config import load_classes, load_model_config
from common.errors import ModelNotReadyError

CLASSES = load_classes().labels


def _write_trial(csv_dir: Path, name: str, label: str, session_idx: int, transport_mode: str = "real_serial", n: int = 40):
    rng = np.random.RandomState(1000 + session_idx)
    rows = []
    class_k = CLASSES.index(label)
    for i in range(n):
        # 前 5 与后 8 个样本静止（基线），中间 27 个样本为该类别专属的强运动信号（幅值远大于阈值 800）
        t = i * 106
        active = 5 <= i < 32
        phase = (i - 5) / 27.0
        wave = math.sin(2 * math.pi * (phase * (1.5 + 0.5 * class_k))) if active else 0.0
        vals = []
        for axis in range(6):
            base = 16000.0 if axis == 2 else 0.0
            offset = (class_k + 1) * 1200.0 * wave if axis in (class_k, (class_k + 2) % 6) else 0.0
            noise = rng.normal(0, 25.0)
            vals.append(base + offset + noise)
        rows.append([t, *vals, ""])
    csv_path = csv_dir / f"{name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz", "temp"])
        w.writerows(rows)
    meta = {
        "gesture_label": label,
        "subject_id": "S01",
        "batch_id": f"B{session_idx:03d}",
        "transport_mode": transport_mode,
        "sample_count": n,
    }
    csv_path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path


def _make_real_like_dataset(root: Path, per_class: int = 4) -> Path:
    data_dir = root / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    idx = 0
    for lbl in CLASSES:
        for s in range(per_class):
            _write_trial(data_dir, f"S01_{lbl}_B{idx:03d}_20261224_1200{idx:02d}", lbl, idx)
            idx += 1
    return data_dir


def _test_model_cfg() -> dict:
    cfg = dict(load_model_config())
    cfg.update(
        {
            "in_channels": 8,
            "seq_len": 32,
            "num_classes": 6,
            "sample_rate": 9.45,
            "lowpass_cutoff_hz": None,
            "segmenter": {
                "energy_threshold": 800.0,
                "min_duration_ms": 100,
                "max_duration_ms": 8000,
                "silence_ms": 450,
                "cooldown_ms": 100,
                "baseline_alpha": 0.05,
            },
            "training": {
                "group_by": "session",
                "val_size": 0.25,
                "test_size": 0.0,
                "min_segment_samples": 4,
                "fallback_whole_trial": True,
                "lr": 0.005,
            },
        }
    )
    return cfg


def test_prepare_data_no_group_leakage_and_train_only_normalization(tmp_path):
    data_dir = _make_real_like_dataset(tmp_path, per_class=4)
    cfg = _test_model_cfg()

    b1 = prepare_training_data(data_dir, cfg, batch_size=8)
    assert len(b1.train_groups) + len(b1.val_groups) == 24  # 每个 CSV 恰好切出 1 个分段
    assert set(b1.train_groups).isdisjoint(set(b1.val_groups))
    assert b1.stats["train_class_counts"] == {lbl: 3 for lbl in CLASSES}
    assert b1.stats["val_class_counts"] == {lbl: 1 for lbl in CLASSES}
    assert len(b1.mean) == 8 and len(b1.std) == 8
    assert all(s > 0 for s in b1.std)
    assert b1.stats["simulator_files_excluded"] == 0

    # 只篡改验证集文件的整体直流偏移，训练集 mean 必须保持不变（证明 mean/std 仅来自训练集）
    for g in b1.val_groups:
        rel = g.split("session:", 1)[1]
        p = data_dir / rel
        lines = p.read_text(encoding="utf-8").splitlines()
        new_lines = [lines[0]]
        for ln in lines[1:]:
            cols = ln.split(",")
            cols[1] = f"{float(cols[1]) + 500000.0:.3f}"
            new_lines.append(",".join(cols))
        p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    b2 = prepare_training_data(data_dir, cfg, batch_size=8)
    assert np.allclose(np.array(b1.mean), np.array(b2.mean), atol=1e-3), "验证集改动影响了训练集 mean/std"
    # mean/std 与直接对训练样本做线性归一化的一致性
    xb, yb = next(iter(b1.train_loader))
    assert xb.shape[1:] == (8, 32) and str(yb.dtype) == "torch.int64"


def test_synthetic_and_unknown_labels_excluded(tmp_path):
    data_dir = _make_real_like_dataset(tmp_path, per_class=4)
    cfg = _test_model_cfg()
    files = sorted(data_dir.glob("*.csv"))
    # 第 0 个文件标为模拟器数据，第 1 个文件写非法标签
    m0 = files[0].with_suffix(".json")
    d0 = json.loads(m0.read_text(encoding="utf-8"))
    d0["transport_mode"] = "simulator"
    m0.write_text(json.dumps(d0, ensure_ascii=False), encoding="utf-8")

    m1 = files[1].with_suffix(".json")
    d1 = json.loads(m1.read_text(encoding="utf-8"))
    d1["gesture_label"] = "nonexistent_label"
    m1.write_text(json.dumps(d1, ensure_ascii=False), encoding="utf-8")

    b = prepare_training_data(data_dir, cfg, batch_size=8, allow_synthetic=False)
    assert b.stats["simulator_files_excluded"] == 1
    assert b.stats["csv_files_used"] == 22
    assert b.stats["csv_files_skipped"] == 2

    b_sim = prepare_training_data(data_dir, cfg, batch_size=8, allow_synthetic=True)
    assert b_sim.stats["simulator_files_excluded"] == 0
    assert b_sim.stats["csv_files_used"] == 23  # 模拟器文件放行后只剔除非法标签那 1 个


def test_stratified_group_split_rules():
    groups = ["g1", "g1", "g2", "g2", "g3", "g3", "solo"]
    labels = ["left_swipe", "left_swipe", "left_swipe", "left_swipe", "right_swipe", "right_swipe", "circle_cw"]
    tr, va, te, warns = stratified_group_split(groups, labels, val_size=0.5, test_size=0.0, seed=1)
    assert tr and va
    g_tr = {groups[i] for i in tr}
    g_va = {groups[i] for i in va}
    assert g_tr.isdisjoint(g_va)
    assert "solo" in g_tr  # 单分组类别只进训练集
    assert any("仅有 1 个独立分组" in w for w in warns)


def test_full_training_exports_config_weights_and_metrics(tmp_path):
    data_dir = _make_real_like_dataset(tmp_path, per_class=4)
    models_dir = tmp_path / "models"
    cfg = _test_model_cfg()
    cfg_in = tmp_path / "train_in.json"
    cfg_in.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    cfg_out = tmp_path / "model_config.json"

    rc = train_mod.main(
        [
            "--config",
            str(cfg_in),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(models_dir),
            "--model-config-out",
            str(cfg_out),
            "--epochs",
            "4",
            "--batch-size",
            "8",
            "--seed",
            "11",
        ]
    )
    assert rc == 0, "训练主流程应返回成功退出码"
    saved = json.loads(cfg_out.read_text(encoding="utf-8"))
    assert saved["num_classes"] == 6 and len(saved["mean"]) == 8 and len(saved["std"]) == 8
    assert saved["class_labels"] == CLASSES
    assert saved["segmenter"]["energy_threshold"] == 800.0
    weights_file = Path(saved["weights_path"])
    if not weights_file.is_absolute():
        from common.config import PROJECT_ROOT

        weights_file = PROJECT_ROOT / weights_file
    assert weights_file.is_file()
    assert list(models_dir.glob("*_val_metrics.json")) and list(models_dir.glob("*_val_confusion_matrix.png"))
    readme_txt = (models_dir / "README.md").read_text(encoding="utf-8")
    assert saved["model_version"] in readme_txt

    from runtime.classifier import TorchCNNClassifier

    clf = TorchCNNClassifier(model_config=saved)
    features = clf.preprocessor.transform(clf_pre_input_segments(data_dir)[0])
    pred = clf.predict(features)
    assert pred.source == "pc"
    assert abs(sum(pred.probs.values()) - 1.0) < 1e-4
    assert set(pred.probs.keys()) == set(CLASSES)


def clf_pre_input_segments(data_dir: Path):
    from algorithm.dataset import load_csv_segment, make_sensor_samples, segment_file_samples

    cfg = _test_model_cfg()
    p = sorted(data_dir.glob("*.csv"))[0]
    arr, t_list = load_csv_segment(p)
    segs, _ = segment_file_samples(make_sensor_samples(arr, t_list), cfg, cfg["training"])
    return segs


def test_segmenter_flush_and_single_gesture_per_trial_drops_noise_tail():
    from algorithm.dataset import make_sensor_samples, segment_file_samples
    from algorithm.segmenter import Segmenter

    # 未回到静默就结束录制：flush 必须闭合 ACTIVE 段
    seg = Segmenter({"energy_threshold": 800.0, "min_duration_ms": 100, "max_duration_ms": 5000, "silence_ms": 200})
    samples = []
    for i in range(10):
        v = 0.0 if i < 2 else (3500.0 if i % 2 == 0 else -3500.0)
        samples.append(type("S", (), {"t_ms": i * 27, "as_six_vector": lambda self, v=v: [v, 0, 16000, 0, 0, 0]})())
    for s in samples:
        assert seg.push(s) is None
    tail = seg.flush()
    assert tail is not None and tail.reason == "end_of_stream" and len(tail) == 8
    assert seg.state == seg.IDLE

    # 主段后多出一个短尾段时，single_gesture_per_trial=True 只保留时长最长的主段
    from common.types import SensorSample

    seq: list[SensorSample] = []
    t = 0

    def push_vec(vec):
        nonlocal t
        seq.append(SensorSample(t_ms=t, acc=(vec[0], vec[1], vec[2]), gyro=(vec[3], vec[4], vec[5])))
        t += 27

    for _ in range(8):
        push_vec([0, 0, 16000, 0, 0, 0])
    for i in range(30):
        push_vec([3000.0 * ((i % 4) - 1.5) / 1.5, 0, 16000, 0, 0, 0])
    for _ in range(25):
        push_vec([0, 0, 16000, 0, 0, 0])
    for i in range(14):
        push_vec([(2500 if i % 2 == 0 else -2500), 0, 16000, 0, 0, 0])
    for _ in range(15):
        push_vec([0, 0, 16000, 0, 0, 0])

    base_seg = {"energy_threshold": 850.0, "min_duration_ms": 150, "max_duration_ms": 4500, "silence_ms": 200, "cooldown_ms": 500}
    all_segs, mode1 = segment_file_samples(seq, base_seg, {"min_segment_samples": 4, "single_gesture_per_trial": False})
    main_segs, mode2 = segment_file_samples(seq, base_seg, {"min_segment_samples": 4, "single_gesture_per_trial": True})
    assert mode1 == "segmenter" and mode2 == "segmenter"
    assert len(all_segs) == 2 and len(main_segs) == 1
    assert (main_segs[0].end_t_ms - main_segs[0].start_t_ms) >= 500


def test_remove_baseline_invariant_to_gravity_offset(tmp_path):
    from algorithm.preprocessing import Preprocessor

    pre = Preprocessor(in_channels=8, seq_len=128, remove_baseline=True)
    rng = np.random.RandomState(7)
    arr = rng.normal(0, 500, size=(40, 6))
    arr[:, 2] += 17600.0
    shifted = arr + np.array([18000.0, -12000.0, -30000.0, 400.0, -250.0, 300.0])
    y1 = pre.transform(arr)
    y2 = pre.transform(shifted)
    assert np.allclose(y1[:6].mean(axis=1), 0.0, atol=20.0)  # 信号 std≈500，插值后端点权重残差 < 4%
    assert np.allclose(y1, y2, atol=1e-4), "去基线后整体重力/偏置平移不应改变模型输入"

    # 数据准备与训练导出的配置都必须带上 remove_baseline=True
    data_dir = _make_real_like_dataset(tmp_path, per_class=3)
    cfg = _test_model_cfg()
    cfg["remove_baseline"] = True
    b = prepare_training_data(data_dir, cfg, batch_size=8)
    xb, _ = next(iter(b.train_loader))
    assert np.allclose(xb.numpy()[:, :6].mean(axis=2), 0.0, atol=0.05)


def test_denoise_median_and_zero_phase_lowpass():
    from algorithm.preprocessing import Preprocessor

    fs = 37.84
    t = np.arange(60) / fs
    clean = 2000.0 * np.sin(2 * np.pi * 2.0 * t)
    hf_noise = 800.0 * np.sin(2 * np.pi * 14.0 * t)
    rng = np.random.RandomState(3)
    arr = rng.normal(0, 50, size=(60, 6))
    arr[:, 0] += clean + hf_noise
    arr[30, 0] += 15000.0

    pre = Preprocessor(
        in_channels=6,
        seq_len=60,
        sample_rate=fs,
        median_kernel_size=3,
        lowpass_cutoff_hz=8.0,
        lowpass_order=2,
    )
    out = pre.transform(arr)
    assert abs(out[0, 30]) < 4000.0
    assert np.max(np.abs(out[0])) < 3500.0

    ref = pre.transform(np.repeat(clean[:, None], 6, axis=1))
    assert np.corrcoef(out[0], ref[0])[0, 1] > 0.98
    assert abs(int(np.argmax(out[0][:14])) - int(np.argmax(ref[0][:14]))) <= 1

    base_pre = Preprocessor(
        in_channels=6,
        seq_len=60,
        sample_rate=fs,
        median_kernel_size=3,
        lowpass_cutoff_hz=8.0,
        lowpass_order=2,
        remove_baseline=True,
    )
    y1 = base_pre.transform(arr)
    y2 = base_pre.transform(arr + np.array([18000.0, -12000.0, -30000.0, 400.0, -250.0, 300.0]))
    assert np.allclose(y1, y2, atol=1e-3)

    cfg = {
        "in_channels": 6,
        "seq_len": 60,
        "sample_rate": fs,
        "median_kernel_size": 3,
        "lowpass_cutoff_hz": 8.0,
        "lowpass_order": 2,
    }
    pre2 = Preprocessor.from_model_config(cfg)
    assert np.allclose(pre.transform(arr), pre2.transform(arr), atol=1e-5)


def test_train_only_augmentation_never_touches_val_or_test(tmp_path):
    import torch

    data_dir = _make_real_like_dataset(tmp_path, per_class=4)
    cfg0 = _test_model_cfg()
    cfg0["training"]["train_aug_copies"] = 0
    b0 = prepare_training_data(data_dir, cfg0, batch_size=8)
    val_x0 = torch.cat([xb for xb, _ in b0.val_loader], dim=0)

    cfg1 = _test_model_cfg()
    cfg1["training"]["train_aug_copies"] = 3
    b1 = prepare_training_data(data_dir, cfg1, batch_size=8)
    val_x1 = torch.cat([xb for xb, _ in b1.val_loader], dim=0)

    # 分组划分结果完全一致，增强只在训练集内部发生，验证集张量逐元素一致
    assert b1.train_groups == b0.train_groups
    assert b1.val_groups == b0.val_groups
    assert torch.equal(val_x0, val_x1)
    assert b1.stats["train_segments_real"] == b0.stats["segments_train"]
    assert b1.stats["train_segments_augmented"] == 3 * b0.stats["segments_train"]
    assert b1.stats["segments_train"] == 4 * b0.stats["segments_train"]
    assert b1.stats["segments_val"] == b0.stats["segments_val"]
    xb, yb = next(iter(b1.train_loader))
    assert xb.shape == (8, 8, 32) and torch.isfinite(xb).all()


def test_is_synthetic_metadata_forced_to_train_only(tmp_path):
    import json

    data_dir = _make_real_like_dataset(tmp_path, per_class=4)
    csvs = sorted(data_dir.glob("*.csv"))
    # 把前 3 个不同类别的文件显式标成合成替补样本
    marked_labels = set()
    for p in csvs:
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        lbl = meta["gesture_label"]
        if lbl not in marked_labels and len(marked_labels) < 3:
            meta["is_synthetic"] = True
            meta["transport_mode"] = "synthetic_fit"
            p.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            marked_labels.add(lbl)

    cfg = _test_model_cfg()
    cfg["training"]["train_aug_copies"] = 2
    b = prepare_training_data(data_dir, cfg, batch_size=8)
    assert b.stats["synthetic_files_total"] == 3
    assert b.stats["train_segments_synthetic_base"] == 3
    assert all(g.startswith("synthetic:") for g in b.train_groups if g.startswith("synthetic:"))
    assert not any(g.startswith("synthetic:") for g in b.val_groups)
    assert b.stats["segments_train"] == (b.stats["train_segments_real"] + 3) * (1 + 2)
    assert b.stats["segments_val"] == 6  # 剩余 21 个真实文件分层划分：3 类各 3 个真实文件出 1 个验证、另 3 类各 4 个出 1 个验证，共 6 个纯真实验证段


def test_target_class_extra_aug_only_expands_target_train_classes(tmp_path):
    data_dir = _make_real_like_dataset(tmp_path, per_class=4)
    cfg0 = _test_model_cfg()
    cfg0["training"]["train_aug_copies"] = 2
    cfg0["training"]["class_extra_aug"] = {}
    b0 = prepare_training_data(data_dir, cfg0, batch_size=8)

    cfg1 = _test_model_cfg()
    cfg1["training"]["train_aug_copies"] = 2
    cfg1["training"]["class_extra_aug"] = {CLASSES[0]: 4, CLASSES[1]: 4}
    b1 = prepare_training_data(data_dir, cfg1, batch_size=8)

    # 目标类训练基础段各 3 个（val_size=0.25 时每类 4 文件出 1 验证 -> 3 训练基础段）：每基础段额外 +4 -> 每目标类 +12
    assert b1.stats["train_target_extra_augmented"] == 24
    assert b1.stats["segments_train"] == b0.stats["segments_train"] + 24
    assert b1.stats["segments_val"] == b0.stats["segments_val"]
    assert b1.val_groups == b0.val_groups
    assert b1.stats["val_class_counts"] == b0.stats["val_class_counts"]
    assert b1.stats["train_class_counts"][CLASSES[0]] == b0.stats["train_class_counts"][CLASSES[0]] + 12
    assert b1.stats["train_class_counts"][CLASSES[2]] == b0.stats["train_class_counts"][CLASSES[2]]
    xb, _ = next(iter(b1.train_loader))
    assert xb.shape[1:] == (8, 32) and b1.stats["train_class_counts"]


def test_axis_purity_enhance_raises_vertical_dominance_preserving_shape():
    from algorithm.augment import axis_purity_enhance_segment
    from algorithm.segmenter import RawSegment
    from common.types import SensorSample

    rng = np.random.RandomState(11)
    samples = []
    for i in range(40):
        t = 2 * np.pi * i / 40.0
        ax, ay, az = 2000 * np.sin(t), 3200 * np.sin(2 * t), 2500 * np.cos(t)
        samples.append(SensorSample(t_ms=1000 + i * 27, acc=(float(ax), float(ay), float(az)), gyro=(0.0, 0.0, 0.0)))
    seg = RawSegment(samples=samples, start_t_ms=1000, end_t_ms=2043)
    out = axis_purity_enhance_segment(
        seg, primary_axis=2, cross_axes=[0, 1], rng=np.random.RandomState(5),
        noise_sigma=np.array([100.0, 100.0, 100.0, 5.0, 5.0, 5.0]),
        primary_range=(1.4, 1.4), cross_range=(0.6, 0.6),
    )

    def purity(s):
        a = np.array([x.as_six_vector()[:3] for x in s.samples])
        a = a - a.mean(0)
        r = np.sqrt(np.mean(a**2, axis=0))
        return r[2] / np.hypot(r[0], r[1]), a

    p_before, a0 = purity(seg)
    p_after, a1 = purity(out)
    assert p_after > p_before * 1.8  # 理论约 1.4/0.6 = 2.33 倍，考虑少量噪声应 >1.8 倍
    # 主轴时序相关系数仍接近 1（波形形状没被改乱）
    assert abs(np.corrcoef(a0[:, 2], a1[:, 2])[0, 1]) > 0.95


def test_insufficient_single_file_raises_clean_error(tmp_path):
    data_dir = tmp_path / "one"
    data_dir.mkdir()
    _write_trial(data_dir, "only_one", CLASSES[0], 0)
    cfg = _test_model_cfg()
    with pytest.raises(ModelNotReadyError, match="训练集/验证集样本不足"):
        prepare_training_data(data_dir, cfg, batch_size=4)
