from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path
from typing import Any

from common.config import PROJECT_ROOT
from common.types import SensorSample

CSV_COLUMNS = ["timestamp_ms", "ax", "ay", "az", "gx", "gy", "gz", "temp"]


class DataRecorder:
    """只把未滤波的原始 SensorSample 写入 CSV，并写同名元数据 JSON；定期 flush 防异常丢数据。"""

    def __init__(self, base_dir: str | Path | None = None, flush_every: int = 20) -> None:
        self.base_dir = Path(base_dir) if base_dir else PROJECT_ROOT / "data" / "raw"
        self.flush_every = max(1, int(flush_every))
        self._lock = threading.Lock()
        self._file = None
        self._writer: csv.writer | None = None
        self._sample_count = 0
        self._meta: dict[str, Any] = {}
        self._meta_path: Path | None = None
        self._csv_path: Path | None = None
        self._last_flush_ts = 0.0

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._file is not None

    @property
    def current_csv_path(self) -> Path | None:
        return self._csv_path

    @property
    def current_meta_path(self) -> Path | None:
        return self._meta_path

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._sample_count

    def start(self, meta: dict[str, Any]) -> Path:
        with self._lock:
            if self._file is not None:
                raise RuntimeError("已在记录中，请先 stop_recording")
            self.base_dir.mkdir(parents=True, exist_ok=True)
            label = str(meta.get("gesture_label", "unlabeled"))
            subject = str(meta.get("subject_id", "unknown"))
            batch = str(meta.get("batch_id", "b0"))
            ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            stem = f"{subject}_{label}_{batch}_{ts}"
            self._csv_path = self.base_dir / f"{stem}.csv"
            self._meta_path = self.base_dir / f"{stem}.json"
            self._file = self._csv_path.open("w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(CSV_COLUMNS)
            self._sample_count = 0
            self._meta = dict(meta)
            self._meta.update(
                {
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                    "csv_file": self._csv_path.name,
                    "sample_count": 0,
                    "filtered": False,
                    "units_note": "acc/gyro 为解析到的原始数值(默认 LSB)，未滤波；t_ms 为上位机单调时钟毫秒",
                }
            )
            self._write_meta_locked()
            self._last_flush_ts = time.monotonic()
            return self._csv_path

    def write_sample(self, sample: SensorSample) -> None:
        with self._lock:
            if self._file is None or self._writer is None:
                return
            temp_value = "" if sample.temp is None else sample.temp
            row = [sample.t_ms, *sample.as_six_vector(), temp_value]
            self._writer.writerow(row)
            self._sample_count += 1
            now = time.monotonic()
            if self._sample_count % self.flush_every == 0 or now - self._last_flush_ts >= 1.0:
                self._file.flush()
                self._last_flush_ts = now
                self._meta["sample_count"] = self._sample_count
                self._write_meta_locked()

    record = write_sample

    def stop(self) -> Path | None:
        with self._lock:
            if self._file is None:
                return self._csv_path
            try:
                self._file.flush()
            finally:
                self._file.close()
            self._file = None
            self._writer = None
            self._meta["sample_count"] = self._sample_count
            self._meta["stopped_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            self._write_meta_locked()
            return self._csv_path

    def _write_meta_locked(self) -> None:
        if self._meta_path is None:
            return
        tmp_path = self._meta_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(self._meta, f, ensure_ascii=False, indent=2)
        tmp_path.replace(self._meta_path)
