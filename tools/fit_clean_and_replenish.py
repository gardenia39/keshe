"""按类别拟合规律剔除偏离明显的手势数据并生成同规律替补样本。

原则与边界：
- 只按信号波形原型相关度与物理时长/幅度规律打分（不看分类模型得分，避免把难样本误删刷分）；
- 跳过 other 背景/负样本类（非目标动作本就允许多样性，不适合用单一动作原型拟合）；
- 每类最多剔除到只剩 2 个真实内点（保留足够真实拟合依据），绝不硬删：原 CSV/JSON 移入备份目录并写报告；
- 生成的替补样本在 sidecar JSON 中显式标记 is_synthetic=True 与来源，训练流水线强制只进训练集。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from common.config import PROJECT_ROOT, load_classes
from algorithm.dataset import load_csv_segment, make_sensor_samples, segment_file_samples
from algorithm.preprocessing import Preprocessor
from algorithm.segmenter import RawSegment
from common.types import SensorSample


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _resample_cols(arr: np.ndarray, n_out: int) -> np.ndarray:
    x_old = np.linspace(0.0, 1.0, num=arr.shape[0])
    x_new = np.linspace(0.0, 1.0, num=n_out)
    return np.stack([np.interp(x_new, x_old, arr[:, c]) for c in range(arr.shape[1])], axis=1)


def analyze_and_plan(
    data_dir: str | Path,
    threshold: float = 1.2,
    min_keep_per_class: int = 2,
    seed: int = 2026,
) -> dict[str, Any]:
    root = Path(data_dir)
    model_cfg = json.loads((PROJECT_ROOT / "configs" / "model_config.example.json").read_text(encoding="utf-8"))
    classes = load_classes()
    pre = Preprocessor(in_channels=8, seq_len=128, remove_baseline=True)

    items: list[dict[str, Any]] = []
    for csv_path in sorted(root.glob("*.csv")):
        meta_path = csv_path.with_suffix(".json")
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("is_synthetic"):
            continue
        lbl = str(meta.get("gesture_label") or "")
        if lbl not in classes.labels:
            continue
        arr, tl = load_csv_segment(csv_path)
        segs, _mode = segment_file_samples(make_sensor_samples(arr, tl), model_cfg, model_cfg.get("training") or {})
        if not segs:
            continue
        seg = max(segs, key=lambda s: s.end_t_ms - s.start_t_ms)
        seg_arr = seg.to_six_array()
        vec = _unit(pre.transform(seg).flatten())
        rms = float(np.sqrt(np.mean((seg_arr - seg_arr.mean(axis=0, keepdims=True)) ** 2)))
        temps: list[float] = []
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    tv = row.get("temp")
                    if tv not in (None, ""):
                        fv = float(tv)
                        if math.isfinite(fv):
                            temps.append(fv)
        except Exception:
            temps = []
        items.append(
            {
                "csv_path": csv_path,
                "meta": meta,
                "lbl": lbl,
                "subj": str(meta.get("subject_id") or ""),
                "dur": int(seg.end_t_ms - seg.start_t_ms),
                "rms": rms,
                "vec": vec,
                "seg_arr": seg_arr,
                "seg_arr_t": [int(s.t_ms) for s in seg.samples],
                "full_arr": arr,
                "temps": temps,
            }
        )

    rows: list[dict[str, Any]] = []
    by_lbl: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_lbl.setdefault(it["lbl"], []).append(it)

    scores_by_id: dict[str, float] = {}
    for lbl, grp in sorted(by_lbl.items()):
        if lbl == "other":
            for it in grp:
                scores_by_id[it["csv_path"].name] = 0.0
            continue
        d_med = float(np.median([g["dur"] for g in grp]))
        r_med = float(np.median([g["rms"] for g in grp])) if float(np.median([g["rms"] for g in grp])) > 0 else 1.0
        for it in grp:
            others = [g for g in grp if g is not it]
            if not others:
                corr = 1.0
            else:
                proto = _unit(np.mean([g["vec"] for g in others], axis=0))
                corr = float(np.dot(it["vec"], proto))
            dur_dev = abs(math.log(max(1.0, it["dur"]) / max(1.0, d_med)))
            rms_dev = abs(math.log(max(1e-6, it["rms"]) / max(1e-6, r_med))) if it["rms"] > 0 else 1.0
            score = (1.0 - corr) + 1.5 * dur_dev + rms_dev
            scores_by_id[it["csv_path"].name] = score
            rows.append(
                {
                    "file": it["csv_path"].name,
                    "label": lbl,
                    "subject": it["subj"],
                    "dur_ms": it["dur"],
                    "dur_rel_median": round(it["dur"] / max(1.0, d_med), 4),
                    "corr_loo_proto": round(corr, 4),
                    "score": round(score, 4),
                    "outlier": False,
                }
            )

    selected: list[dict[str, Any]] = []
    for lbl, grp in sorted(by_lbl.items()):
        if lbl == "other":
            continue
        cands = sorted(
            [g for g in grp if scores_by_id[g["csv_path"].name] >= float(threshold)],
            key=lambda g: scores_by_id[g["csv_path"].name],
            reverse=True,
        )
        max_remove = max(0, len(grp) - max(1, int(min_keep_per_class)))
        chosen = cands[:max_remove]
        chosen_names = {c["csv_path"].name for c in chosen}
        for r in rows:
            if r["file"] in chosen_names:
                r["outlier"] = True
        for c in chosen:
            selected.append({"item": c, "score": scores_by_id[c["csv_path"].name]})

    rng = np.random.RandomState(seed)
    plans: list[dict[str, Any]] = []
    for sel in selected:
        out_item = sel["item"]
        lbl = out_item["lbl"]
        chosen_names = {s["item"]["csv_path"].name for s in selected if s["item"]["lbl"] == lbl}
        inliers = [g for g in by_lbl[lbl] if g["csv_path"].name not in chosen_names]
        n_target = max(16, int(round(float(np.median([g["seg_arr"].shape[0] for g in inliers])))))
        resampled = np.stack([_resample_cols(g["seg_arr"], n_target) for g in inliers], axis=0)
        mean_wave = resampled.mean(axis=0)
        std_wave = resampled.std(axis=0)

        sig_est = np.median(
            np.array([np.maximum(g["full_arr"][:8, :6].std(axis=0), 1.0) for g in inliers]), axis=0
        )
        sig_floor = np.array([20.0, 20.0, 20.0, 2.0, 2.0, 2.0])
        noise_std = 0.45 * std_wave + 0.6 * np.maximum(sig_est, sig_floor)
        synth_arr = mean_wave + rng.normal(0.0, 1.0, size=(n_target, 6)) * noise_std

        d_target_ms = float(np.median([g["dur"] for g in inliers]))
        dt_step = max(1.0, d_target_ms / max(1, n_target - 1))
        synth_t = [int(round(1_000_000 + i * dt_step)) for i in range(n_target)]
        synth_samples = [
            SensorSample(
                t_ms=t,
                acc=(float(r[0]), float(r[1]), float(r[2])),
                gyro=(float(r[3]), float(r[4]), float(r[5])),
                temp=None,
            )
            for t, r in zip(synth_t, synth_arr)
        ]
        syn_seg = RawSegment(samples=synth_samples, start_t_ms=synth_t[0], end_t_ms=synth_t[-1], reason="fit_replacement")
        syn_vec = _unit(pre.transform(syn_seg).flatten())
        proto_vec = _unit(np.mean([g["vec"] for g in inliers], axis=0))
        fit_corr = float(np.dot(syn_vec, proto_vec))

        temp_vals = [t for g in inliers for t in g["temps"]]
        temp_val = round(float(np.median(temp_vals)), 2) if temp_vals else ""
        temp_list = [temp_val] * n_target

        plans.append(
            {
                "outlier_name": out_item["csv_path"].name,
                "label": lbl,
                "outlier_score": round(sel["score"], 4),
                "inlier_files": [g["csv_path"].name for g in inliers],
                "synth_arr": synth_arr,
                "synth_t": synth_t,
                "temp_list": temp_list,
                "fit_corr": fit_corr,
                "n_target": n_target,
                "d_target_ms": round(d_target_ms, 1),
            }
        )

    rows.sort(key=lambda r: r["score"], reverse=True)
    return {"items": items, "rows": rows, "selected": selected, "plans": plans}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按类别拟合规律剔除异常录制并生成等量的拟合替补样本")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--threshold", type=float, default=1.2, help="综合偏离分数阈值（达到即判为偏离大候选）")
    parser.add_argument("--min-keep-per-class", type=int, default=2, help="每类至少保留的真实内点数量")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--backup-dir", default=None, help="原异常 CSV/JSON 的备份目录（必填于非 dry-run，且不能与被清理目录相同）")
    parser.add_argument("--dry-run", action="store_true", help="只打印分析与替补计划，不移动也不写入任何文件")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir).resolve()
    result = analyze_and_plan(data_dir, args.threshold, args.min_keep_per_class, args.seed)

    print(f"分析目录: {data_dir} | 有效非合成文件: {len(result['items'])} | 阈值: {args.threshold}")
    print("偏离分数排序（前 10）：")
    for r in result["rows"][:10]:
        mark = " <OUTLIER>" if r["outlier"] else ""
        print(
            f"  score={r['score']:.3f} {r['label']:12s} {r['subject']} dur={r['dur_ms']}ms "
            f"(/med={r['dur_rel_median']}) corrLOO={r['corr_loo_proto']}{mark} {r['file']}"
        )
    print(f"拟剔除 {len(result['selected'])} 个，将生成等量替补 {len(result['plans'])} 个：")
    for p in result["plans"]:
        print(
            f"  [{p['label']}] 删 {p['outlier_name']} (score={p['outlier_score']}) -> "
            f"替补 {p['n_target']} 点、目标时长~{p['d_target_ms']}ms、与拟合原型相关度={p['fit_corr']:.3f}"
        )

    if args.dry_run:
        print("[dry-run] 未移动或写入任何文件")
        return 0

    if not result["plans"]:
        print("没有超过阈值的异常文件，未做任何修改")
        return 0

    if not args.backup_dir:
        parser.error("非 dry-run 执行时必须指定 --backup-dir 以备份被移出的原始数据")
    backup_dir = Path(args.backup_dir).resolve()
    if backup_dir == data_dir:
        parser.error("backup-dir 不能与 data-dir 相同")

    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    report_rows = result["rows"]
    written_files = []

    for idx, p in enumerate(result["plans"], start=1):
        out_csv = data_dir / p["outlier_name"]
        out_json = out_csv.with_suffix(".json")
        if not out_csv.is_file():
            raise FileNotFoundError(f"待移出的文件不存在（可能重复执行）: {out_csv}")
        shutil.move(str(out_csv), str(backup_dir / out_csv.name))
        if out_json.is_file():
            shutil.move(str(out_json), str(backup_dir / out_json.name))

        new_name = f"FITREP_{p['label']}_{ts}_{idx:02d}.csv"
        new_csv = data_dir / new_name
        with new_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz", "temp"])
            for t, r, tv in zip(p["synth_t"], p["synth_arr"], p["temp_list"]):
                w.writerow([int(t), *[round(float(v), 2) for v in r], tv])
        meta = {
            "subject_id": "FIT_SYNTH",
            "gesture_label": p["label"],
            "batch_id": "FIT01",
            "transport_mode": "synthetic_fit",
            "is_synthetic": True,
            "synthetic_method": "class_prototype_residual_fit",
            "replaces_file": p["outlier_name"],
            "generated_from_files": p["inlier_files"],
            "fit_prototype_corr": round(p["fit_corr"], 4),
            "fit_replaced_outlier_score": p["outlier_score"],
            "baudrate_config": "115200",
            "encoding": "utf-8",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "csv_file": new_name,
            "sample_count": int(p["n_target"]),
            "filtered": False,
            "note": "按同类剩余真实内点拟合均值与残差规律生成的替补样本（非新采集真实数据，训练时强制只进训练集）",
        }
        new_csv.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        written_files.append(new_name)

    report = {
        "created_at": ts,
        "data_dir": str(data_dir),
        "backup_dir": str(backup_dir),
        "threshold": args.threshold,
        "min_keep_per_class": args.min_keep_per_class,
        "scores": report_rows,
        "removed_and_replaced": [
            {
                "removed_file": p["outlier_name"],
                "label": p["label"],
                "outlier_score": p["outlier_score"],
                "replacement_file": wname,
                "replacement_n": p["n_target"],
                "replacement_target_dur_ms": p["d_target_ms"],
                "replacement_corr_with_class_inlier_proto": round(p["fit_corr"], 4),
                "fit_source_real_files": p["inlier_files"],
            }
            for p, wname in zip(result["plans"], written_files)
        ],
        "note": "removed 原始 CSV/JSON 已移动到 backup_dir 未删除；replacement 文件 is_synthetic=true，训练流水线强制只进训练集。",
    }
    (backup_dir / "fit_clean_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：移出 {len(written_files)} 个原始异常文件至 {backup_dir}，新增 {len(written_files)} 个拟合替补文件到 {data_dir}")
    print(f"报告已保存: {backup_dir / 'fit_clean_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
