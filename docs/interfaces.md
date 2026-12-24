# 统一接口契约（与实际代码一致）

本文签名与当前生成代码保持一致；修改接口必须同步更新本文并通知 A/B/C/D。Python 类型注解中的 `|` 写法对应 Python 3.10+。

## 1. 公共数据类型（`common/types.py`）

```python
@dataclass(frozen=True)
class SensorSample:
    t_ms: int                                    # 毫秒时间戳（默认解析器用 monotonic 时钟毫秒）
    acc: tuple[float, float, float]              # 默认保存解析到的原始数值（LSB），未换算未滤波
    gyro: tuple[float, float, float]             # 原始陀螺仪数值（LSB）
    temp: float | None = None                    # 摄氏度温度，缺测可为 None
    seq: int | None = None                       # 解析器内部序号或固件帧序号（可选）
    def as_six_vector(self) -> list[float]: ...   # 固定顺序 [ax, ay, az, gx, gy, gz]

@dataclass(frozen=True)
class Prediction:
    label: str           # 英文内部标签，来自 classes.json，如 left_swipe；拒识事件为 "rejected"
    display_name: str    # 中文显示名（classes.json 映射；拒识为 "未识别（低置信度拒识）"）
    confidence: float    # 置信度 [0, 1]（拒识事件保留原分类器最高概率值）
    probs: dict[str, float]
    source: str          # "mock"（模拟分类器）| "pc"（PC 真实模型）| "stm32"（预留：MCU 端推理结果）
    timestamp_ms: int    # 结果时间戳（wall clock 毫秒，便于界面按本地时间显示）

@dataclass
class ParseResult:
    samples: list[SensorSample]      # 本批新解析出的样本
    status_messages: list[str]       # 非数据状态行，如“正在采集”“结束采集”
    errors: list[str]                # 本批解析错误摘要（单批最多列出 50 条防刷屏，总数在 parser.total_errors）
```

类别集中在 `configs/classes.json`：`0 left_swipe(向左挥)`、`1 right_swipe(向右挥)`、`2 up_swipe(向上挥)`、`3 down_swipe(向下挥)`、`4 circle_cw(顺时针画圆)`、`5 other(其他/非目标手势)`。加载接口：

- `common.config.load_classes(path=None) -> ClassRegistry`：`labels`、`display_names`、`label_to_id`、`id_to_label`、`num_classes`、`display_name_for(label)`。
- `common.config.load_app_config(path=None) -> dict`、`load_model_config(path=None) -> dict`（未提供 path 时优先读 `configs/model_config.json`，不存在则读 `model_config.example.json`）。
- 异常类：`GestureRecogError` 基类下的 `ConfigError`、`ModelNotReadyError`、`TransportError`（`common/errors.py`）。

## 2. 配置字段（`configs/model_config.example.json`）

| 字段 | 默认值 | 用途 |
| --- | --- | --- |
| `model_version` | `"cnn1d_v1_untrained"` | 模型版本标识，写入权重导出记录与报告 |
| `in_channels` | `8` | 模型输入通道数（6 轴 + 加速度模长 + 陀螺模长；Preprocessor 支持 6 或 8） |
| `seq_len` | `128` | 重采样后的每通道时间步长 L |
| `sample_rate` | `10` | 原始采样率 Hz（真机实测约 9.45～10 Hz；用于低通截止频率合法性检查，默认关闭低通时不影响插值） |
| `num_classes` | `6` | 分类类别数，必须与 `classes.json` 数量一致（训练前强制校验） |
| `mean` / `std` | 长度 8 的 0 / 1 数组 | 逐通道归一化均值与标准差（由训练脚本仅基于**训练集**分段统计，训练后自动写入 `configs/model_config.json`） |
| `confidence_threshold` | `0.6` | 在线低置信度拒识阈值 |
| `cooldown_ms` | `1500` | 在线输出结果后的冷却时间 |
| `weights_path` | `"models/best_model.pt"` | 权重文件路径（训练后自动写入带时间戳的新权重相对/绝对路径；不存在时抛 `ModelNotReadyError`） |
| `dropout` | `0.3` | 分类头 Dropout 比例 |
| `class_labels` | 可选，`list[str]` | 模型输出 logit 下标对应的标签顺序（训练时写入）；提供时 `TorchCNNClassifier.predict` 按此映射 `probs` 键，缺省回退为按 `classes.json` id 升序映射 |
| `segmenter` | 字典（可选） | 分段器参数（`energy_threshold`/`min_duration_ms`/`max_duration_ms`/`silence_ms`/`cooldown_ms`/`baseline_alpha`），训练切窗与在线推理共用 |
| `training` | 字典（可选） | 离线数据准备参数：`group_by`（`"session"` 按录制 CSV 分组防泄漏，单受试者也可用；`"subject"` / `"batch"`）、`val_size`、`test_size`、`min_segment_samples`、`fallback_whole_trial`、`lr` |

## 3. 传输、命令与解析（`host/`）

统一传输接口 `host.serial_transport.BaseTransport`（抽象基类）：

```python
is_open: bool                      # 属性（property）
open() -> None
close() -> None
write(data: bytes) -> int          # 返回写入字节数
read(size: int) -> bytes           # 超时无数据返回 b""（非阻塞永久挂起）
```

- `PySerialTransport(port: str, baudrate: int = 115200, timeout_s: float = 0.05)`：延迟导入 pyserial，8N1 无流控。
- 自 2026-12-25 起上位机**仅保留真实串口**：`SimulatedTransport` 与 `simulator/` 模块已删除，界面无“内置模拟器/传输模式”选项。单元测试需要无硬件链路时，通过 `monkeypatch` 替换 `host.app_controller.PySerialTransport` 注入假 `BaseTransport` 对象测试，不内置模拟串口产品功能。

命令封装函数（集中在 `host/protocol_parser.py`）：

```python
build_start_command(encoding: str = "utf-8", line_ending: str = "\n", command: str | None = None) -> bytes
build_stop_command(encoding: str = "utf-8", line_ending: str = "\n", command: str | None = None) -> bytes
build_calibrate_command(encoding: str = "utf-8", line_ending: str = "\n", command: str | None = None) -> bytes
```

解析器 `ProtocolParser`：

```python
__init__(self, encoding="utf-8", sample_pattern=DEFAULT_SAMPLE_PATTERN,
         max_line_bytes=512, error_history_limit=100,
         status_prefixes=DEFAULT_STATUS_PREFIXES, sample_period_ms=10,
         temp_input_mode="already_celsius", extra_sample_patterns=None)
from_app_config(cls, cfg: dict | None = None, encoding: str | None = None,
                sample_period_ms: int | None = None) -> ProtocolParser
feed(self, data: bytes) -> ParseResult
flush_pending(self) -> ParseResult
# 只读统计属性：total_samples, total_errors, total_status, recent_errors(deque)
```

## 4. 分段与预处理（`algorithm/`，B 负责）

```python
@dataclass
class RawSegment:                       # algorithm/segmenter.py
    samples: list[SensorSample]
    start_t_ms: int
    end_t_ms: int
    reason: str = ""                    # "silence" | "max_duration" | "test" 等闭合原因
    def to_six_array(self) -> np.ndarray # shape (N, 6), float64
    def __len__(self) -> int

class Segmenter:
    IDLE = "IDLE"; ACTIVE = "ACTIVE"; COOLDOWN = "COOLDOWN"
    def __init__(self, config: dict | None = None, **overrides)
    state: str                          # 当前状态字符串
    def push(self, sample: SensorSample) -> RawSegment | None
    def reset(self) -> None
```

默认阈值参数（均可由 `config` 字典或关键字覆盖，源码中已标 `TUNE/B` 调参待办）：`energy_threshold=500.0`（相对 EMA 基线的 6 轴 RMS 偏离）、`min_duration_ms=150`、`max_duration_ms=1500`、`silence_ms=200`、`cooldown_ms=500`（分段器内部状态冷却，与 OnlineEngine 的结果输出冷却相互独立）、`baseline_alpha=0.05`。离线数据切片与在线推理必须复用本类。

```python
class Preprocessor:                     # algorithm/preprocessing.py
    def __init__(self, in_channels=8, seq_len=128, mean=None, std=None,
                 sample_rate=100.0, lowpass_cutoff_hz=None)
    @classmethod
    def from_model_config(cls, cfg: dict) -> Preprocessor
    def transform(self, segment: RawSegment | np.ndarray | Sequence[SensorSample]) -> np.ndarray
    __call__ = transform
```

输入约定：`RawSegment`、`SensorSample` 序列、`(N, 6)` 或 `(N, 8)` 二维 `ndarray`（行=时间步，列顺序 `ax, ay, az, gx, gy, gz`）。输出固定 `(in_channels, seq_len)`（默认 `(8, 128)`）`float32`，通道顺序 `[ax, ay, az, gx, gy, gz, |acc|, |gyro|]`，用 `np.interp` 线性重采样后做 `(x - mean) / std` 归一化。`lowpass_cutoff_hz` 默认 `None`（关闭滤波），开启时为一阶 RC 因果低通。

其他算法接口：

- `features.extract_statistical_features(x: np.ndarray) -> np.ndarray`：输入 `(N, C)` 二维（N 时间步，C 通道）或一维数组，按列求 `mean, std, max, min, ptp, rms` 拼接为一维向量。
- `features.train_baseline_sklearn(X, y, model_type: str = "rf", **kwargs)`：延迟导入 sklearn，支持 `"rf"`（随机森林）、`"et"`（ExtraTrees）、`"logreg"`（逻辑回归）、`"svm"`（缺依赖抛 `ModelNotReadyError`）。
- `models.build_cnn_model(config: dict | None = None)`：延迟导入 torch，返回 4 块 `Conv1d(k=5,padding=2)+BN+ReLU+MaxPool(2)`（通道 `16->32->64->64`）+ `AdaptiveAvgPool1d(1)` + `Flatten` + `Dropout` + `Linear(64,num_classes)` 的 `nn.Module`；输入 `(B, in_channels, seq_len)`。
- `dataset.load_csv_segment(csv_path) -> tuple[np.ndarray, list[int]]`：返回 `(N,6)` 与 `t_ms` 列表。
- `dataset.GestureDataset(X, y=None, transform=None)`：包装 torch Dataset（未装 torch 实例化抛 `ModelNotReadyError`）。
- `dataset.group_split(subjects_or_sessions, labels=None, test_size=0.2, seed=42)`：按组随机划分训练/测试索引，同一组绝不跨两边。
- `dataset.stratified_group_split(groups, labels, val_size=0.2, test_size=0.0, seed=42) -> (train_idx, val_idx, test_idx, warnings)`：按组主导标签分层划分，同一组绝不跨集。
- `dataset.prepare_training_data(data_dir, cfg, batch_size=32, classes=None, allow_synthetic=False) -> TrainingBundle`：
  - 读取 `data_dir` 下 CSV 与同名 `.json`（标签取 `gesture_label`，缺失时按已知标签从 recorder 文件名匹配；非法/缺失标签跳过并记入 `stats["skipped_examples"]`）；
  - 默认剔除 `transport_mode == "simulator"` 的文件（`allow_synthetic=True` 仅调试时放行），防止合成数据混入真实训练集；
  - 每个文件用独立 `Segmenter(cfg)` 切窗（`min_segment_samples` 过滤碎片；无分段且 `fallback_whole_trial=True` 时整试次兜底并单独统计）；
  - 在划分完成后**仅用训练集分段**计算 `(in_channels,)` 的 `mean/std`（特征为插值后的 `[ax,ay,az,gx,gy,gz,|acc|,|gyro|]`），再统一变换所有子集构造 `DataLoader`；
  - `TrainingBundle` 字段：`train_loader`、`val_loader`、`test_loader|None`、`mean`、`std`、`class_labels`、`stats`（文件/分组/类别计数与 warnings）、`train_groups`、`val_groups`、`test_groups`。
- `evaluate.compute_metrics(y_true, y_pred, labels) -> dict`：返回 `{"labels": [...], "confusion_matrix": [[int]], "per_class": {label: {"precision","recall","f1","support"}}, "macro_f1": float, "accuracy": float, "num_samples": int}`。
- `evaluate.save_confusion_matrix_plot(metrics: dict, out_path) -> Path`、`save_metrics_json(metrics: dict, out_path) -> Path`。

## 5. 分类器与在线推理（`runtime/`，D 负责）

```python
class BaseClassifier(ABC):
    def predict(self, features) -> Prediction: ...

class MockClassifier(BaseClassifier):
    def __init__(self, classes=None, sequence=None, confidence=0.86)
    def predict(self, features=None) -> Prediction  # source 恒为 "mock"，确定性轮换 sequence

class TorchCNNClassifier(BaseClassifier):
    def __init__(self, model_config=None, weights_path=None, classes=None, device="cpu")
    def predict(self, features) -> Prediction       # 输入 (C,L) 或 (B,C,L)，source 为 "pc"
```

`TorchCNNClassifier` 在 `__init__` 中即检查：配置字段与 `mean/std` 长度 → 权重文件存在（否则 `ModelNotReadyError`）→ torch 可用（否则 `ModelNotReadyError`）→ 构建模型、加载 state_dict、`.to(device)`、`.eval()`。`predict` 内部使用 `model.eval()` 与 `torch.no_grad()` 执行 softmax 得到各类概率。

```python
class OnlineEngine:
    def __init__(self, classifier: BaseClassifier, segmenter=None, preprocessor=None,
                 confidence_threshold: float | None = None, cooldown_ms: int | None = None,
                 queue_maxsize: int = 256, on_result: Callable[[Prediction], None] | None = None,
                 on_error: Callable[[str], None] | None = None)
    is_running: bool                      # 只读属性
    dropped_samples: int                  # 队列满丢弃的新样本计数
    suppressed_segments: int              # 冷却期被抑制的分段计数
    emitted_count: int
    def start(self) -> None
    def stop(self, timeout_s: float = 2.0) -> None
    def feed_sample(self, sample: SensorSample) -> None    # 线程安全，非阻塞
    def add_listener(self, callback: Callable[[Prediction], None]) -> None
    def reset_cooldown(self) -> None
    def process_segment(self, segment) -> Prediction | None
```

`OnlineEngine` 构造时优先复用 `classifier.preprocessor` 与 `classifier.cfg`（`segmenter` 参数）以保证训练/在线一致；`classifier` 非真实模型（无 `preprocessor` 属性）时才从活动 `model_config.json` 构建。

离线训练命令行（`python -m algorithm.train`）：

```powershell
.\.venv\Scripts\python.exe -m algorithm.train --data-dir data/raw --epochs 30 --batch-size 32
# 可选参数：--config 输入配置模板、--output-dir 权重输出目录(默认 models)、--model-config-out 默认 configs/model_config.json、--allow-synthetic 调试放行合成数据
```

- 训练前先用 `prepare_training_data` 准备数据，数据不足时返回退出码 `1` 且不生成权重或伪造指标。
- 每次训练保存新权重 `models/cnn1d_YYYYMMDD_HHMMSS.pt`（不覆盖旧权重）、最优 val_loss 的 `state_dict`、`<model_version>_val_metrics.json` 和 `<model_version>_val_confusion_matrix.png`（基于 best 权重在验证集上实算）。
- 自动写入 `configs/model_config.json`（含 `mean/std`、`class_labels`、`segmenter`、`weights_path`、`training_summary`），写入前若已有旧文件会先备份为 `model_config.backup_<时间戳>.json`；同时在 `models/README.md` 追加“训练版本登记表”一行。

`OnlineEngine` 明确行为规则：

1. 队列满时丢弃**新到样本**，`dropped_samples += 1`。
2. 分类结果 `confidence < confidence_threshold` 时包装为拒识事件：`label="rejected"`、`display_name="未识别（低置信度拒识）"`，`confidence` 保留原值，`source` 与 `probs` 透传。高置信度的 `other` 类保留为 `"other"`（非目标手势），界面与拒识区分显示。
3. **冷却规则**：每发出一个事件（含拒识事件）更新内部 `_last_emit_ms`；距离上次发出小于 `cooldown_ms` 的分段不再输出，`suppressed_segments += 1` 并返回 `None`。
4. 回调 `on_result` 在 `OnlineEngine` 后台线程中被调用；在 Qt 应用中由控制器以 `self.prediction_ready.emit` 作为回调，通过 Qt 队列信号切回主线程。

## 6. 记录、质检、外部交互（`runtime/`）

- `DataRecorder(base_dir=None, flush_every=20)`：`start(meta: dict) -> Path`（返回 CSV 路径）、`write_sample(sample)`（别名 `record`）、`stop() -> Path | None`、`is_recording`、`current_csv_path`、`sample_count`。CSV 列固定 `timestamp_ms,ax,ay,az,gx,gy,gz,temp`；同名 `.json` 元数据含 `gesture_label`、`subject_id`、`batch_id`、`filtered: false`、`sample_count` 等。
- `validate_dataset(data_dir, min_samples=100, imbalance_ratio=3.0) -> dict` 与命令行 `python -m runtime.dataset_validator --data-dir ...`：只读检查缺列、NaN/Inf/非数值、样本数过少、标签是否在 `classes.json` 合法、元数据完整性与类别文件数比例。
- `InteractionController(mapping=None, enabled=False, cooldown_ms=2000, require_confirmation=True, on_notify=None)`：`handle_prediction(pred: Prediction, confirmed: bool = False) -> str`。默认关闭，即使启用也只写提示/日志，未接入任何真实键盘控制。

## 7. 组合根 `AppController` 方法与信号（`host/app_controller.py`）

```python
open_connection(port: str | None = None,
                baudrate: int | None = None, encoding: str | None = None) -> bool  # 仅打开真实串口 PySerialTransport
close_connection() -> None
start_acquisition() -> bool
stop_acquisition() -> bool
send_calibrate() -> bool
start_recording(meta: dict) -> str        # 返回 CSV 路径字符串；重复开始抛 RuntimeError
stop_recording() -> str                   # 返回保存路径字符串
recognize_file(path: str) -> Prediction | None  # Mock 时拒绝伪造并返回 None；真实模型下按 Segmenter 分段预测并聚合各段概率投票，无分段时整段兜底
load_real_model(weights_path=None, model_config=None) -> bool  # model_config 缺省读 ACTIVE_MODEL_CONFIG_FILE(configs/model_config.json)；成功经 set_classifier 重置在线引擎
auto_load_real_model() -> bool                 # ACTIVE_MODEL_CONFIG_FILE 存在才尝试加载，不存在则保持 Mock 并写 last_model_message
set_classifier(classifier: BaseClassifier) -> None
get_plot_snapshot() -> tuple[np.ndarray, np.ndarray]  # (t[N],) 与 (6, N)
clear_plot_buffer() -> None                           # 清空曲线显示缓冲（不清累计样本数/记录/在线队列），供“清空曲线”按钮同时清缓冲与控件
estimate_sample_rate() -> float
shutdown() -> None
```

只读属性：`is_connected`、`is_acquiring`、`is_recording`、`total_samples`、`parse_errors`、`is_mock_classifier`、`total_bytes_received`、`connected_elapsed_s`、`mode_badge() -> tuple[bool, str]`（首元素为 `is_warning`，仅真实串口+真实模型同时就绪时为 `False`）。

Qt 信号（界面通过这些信号拿数据，不直接读串口或加载权重）：

- `samples_batch_received(object)`：`list[SensorSample]`
- `prediction_ready(object)`：`Prediction`（含 `label="rejected"` 的拒识事件）
- `status_message(str)`
- `connection_changed(bool, str)`：是否连接、描述文本
- `acquisition_changed(bool)`
- `recording_changed(bool, str)`：是否记录中、当前/最近 CSV 路径
- `parse_stats_changed(int, int, int, float)`：累计样本数、累计解析错误数、引擎队列丢弃数、估算采样频率 Hz
- `offline_result(object, str)`：`Prediction` 或 `None`、说明文本
- `raw_bytes_received(bytes)`：未过解析器的原始接收字节（供原始监视区）
- `classifier_changed(bool, str)`：当前分类器是否为真实模型（`True`=TorchCNN，非“本次操作成功”标志）、当前模型说明信息

只读属性/字段补充：`last_model_message: str`（最近一次真实模型加载结果说明，界面“模型状态”标签直接显示）。

## 8. 界面与登录（`host/ui/`）

- `AuthService(users: dict | None = None)`：`verify(username: str, password: str) -> bool`。默认 `admin`/`123456`（演示专用）。
- `LoginWindow(auth_service=None)`：信号 `login_succeeded()`，登录成功后创建并显示 `MainWindow`。
- `MainWindow(controller: AppController | None = None)`：`closeEvent` 停止刷新定时器并调用 `controller.shutdown()`。
  - 构造完成后在连接信号后自动调用 `controller.auto_load_real_model()`；若存在有效 `model_config.json` 与权重则自动切换为真实模型，否则保持 `MockClassifier` 并在“模型状态”标签写明原因。
  - 提供 `load_model_btn`（“加载/刷新真实模型”）热加载按钮与 `model_status_label` 状态标签，订阅 `classifier_changed` 实时刷新徽标与状态文本。
