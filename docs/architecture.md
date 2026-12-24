# 系统架构与线程模型

## 1. 总体数据流（ASCII 图）

```text
                        +---------------------------------------+
                        |              PyQt5 主线程 (UI)         |
                        |  MainWindow / LoginWindow (host/ui)    |
                        |  - 只读写控件、曲线、表格              |
                        |  - QTimer(40ms ≈ 25Hz) 定时刷新曲线    |
                        +-------------------+-------------------+
                                            |
                  调用公开方法               |  Qt 信号(pyqtSignal)跨线程队列投递
                                            v
+----------------------+          +-----------------------+          +--------------------+
| PySerialTransport    |          | AppController         |          | DataRecorder       |
| (host/serial_        |          | (host/app_controller) |          | (runtime/recorder) |
|  transport.py)       |          | 组合根/总调度          |          | 原始CSV + 元数据JSON|
+----------+-----------+          +-----------------------+
           | write(仅显式开启命令发送时) |          | SerialWorker(QThread)   |
           v                            +-----------+-----------+
   DAPLink CDC 虚拟串口（COM3 @ 115200）              | read(4096) bytes
   （STM32 UART -> DAPLink U_TX/U_RX 桥接）            v
                                           bytes_received = pyqtSignal(bytes)
                                                    | (host/serial_worker)
                                                    | 循环带超时read+退出Event
                                            |
                                            v  _on_bytes()（主线程槽函数）
                              +---------------------------+
                              | ProtocolParser            |
                              | (host/protocol_parser.py) |
                              | 字节缓冲 -> \n切行 -> 正则  |
                              | -> ParseResult(samples/   |
                              |    status_messages/errors)|
                              +------+-----------+--------+
                                     |           |
                     samples         |           | samples(仅引擎运行时 feed_sample)
                      |              v           v
                      |    曲线 deque 缓冲   +-----------------------+
                      |    (maxlen=500,     | OnlineEngine 后台线程   |
                      |     加锁保护)        | (runtime/online_engine)|
                      |                     | 有界Queue(maxsize=256)  |
                      |                     |   -> Segmenter         |
                      |                     |   -> Preprocessor      |
                      |                     |   -> BaseClassifier    |
                      |                     |  (Mock 或 TorchCNN)    |
                      |                     +-----------+-----------+
                      |                                 | Prediction (含拒识)
                      |                                 v  on_result 回调里发射
                      |                                 | controller.prediction_ready
                      v                                 v （Qt 信号自动回主线程更新UI）
                 SixChannelPlot                  MainWindow 结果区/历史表
```

## 2. 为什么工作线程绝不直接更新界面控件

Qt 的 GUI 对象（`QWidget` 子类、`QProgressBar`、`QTableWidget`、`QPlainTextEdit`，以及 pyqtgraph 的图元重绘）都只在 **GUI 主线程**中保证线程安全。后台串口线程如果直接调用 `label.setText()` 或 `curve.setData()`，会与主线程的绘制事件并发访问内部 Qt 数据结构，典型后果是偶发崩溃、花屏或退出时死锁。

因此本项目规定：

1. `SerialWorker` 只做 `transport.read()` 并发射 `bytes_received = pyqtSignal(bytes)`，不碰任何控件。
2. 跨线程信号默认采用 `Qt.QueuedConnection`：字节解析在主线程槽函数 `_on_bytes` 中完成，解析结果批量更新一次曲线缓冲并发射一次批量信号，**不是每收到一个字节就重绘曲线**。
3. 界面曲线刷新由 `QTimer`（默认 40ms ≈ 25Hz）从控制器加锁快照中读取数据重绘。“暂停刷新显示”只暂停这个槽函数对曲线组件的写入，底层串口接收、记录、推理队列照常运行。
4. `OnlineEngine` 在独立 Python 守护线程中做分段和推理，识别完成后通过 `on_result=self.prediction_ready.emit` 发射 Qt 信号，由 Qt 事件循环安全投递回主线程 `_on_prediction`。

## 3. 线程清单与干净退出顺序

| 线程 | 创建位置 | 唤醒/阻塞机制 | 退出方式 |
| --- | --- | --- | --- |
| UI 主线程 | `python -m host` 的 `QApplication` | Qt 事件循环 + QTimer | `closeEvent` 调用 `controller.shutdown()` |
| 串口读取 `SerialWorker` | `AppController.open_connection()` | `transport.read(4096)`（内部超时 50ms） | `worker.stop()` 置退出标志 → `worker.wait(2500)` → `deleteLater()` |
| 在线推理线程 | `OnlineEngine.start()` | 有界 `Queue.get(timeout=0.05)` + 哨兵 `None` | `engine.stop()` 置 Event、投哨兵、`join(2.0s)` |

`AppController.shutdown()` 的严格顺序为：

1. 停止数据记录（flush 并关闭 CSV、写最终元数据 JSON）；
2. 停止采集（被动只收模式下不向串口写停止字节；仅 `real_serial_auto_send_commands=true` 时才发送停止命令）并停止在线引擎线程；
3. 停止并等待 `SerialWorker` 退出（超时保护），再关闭 `transport`；
4. `MainWindow.closeEvent` 先停界面 `QTimer` 再调用上述 `shutdown()`，且通过 `_closed` / `_shutdown_done` 标志保证幂等。

## 4. 有界与背压设计

- **OnlineEngine 输入队列**：默认上限 256。若算法推理速度跟不上输入速率（真机实测约 10 Hz），队列满时**丢弃新到样本**并累加 `dropped_samples` 显示在界面上，防止内存无限增长或积压历史动作导致延迟越来越大。
- **结果冷却**：每次输出事件（含低置信拒识事件）后按 `cooldown_ms` 冷却，冷却期内产生的候选分段直接计数抑制，避免一次动作刷屏。
- **协议解析保护**：按 `\n` 切整行，半行留在字节缓冲；单行超过 `max_line_bytes`（默认 512）进入丢弃态直到下一个换行符，防止异常字节流撑爆内存；`recent_errors` 为固定长度 `deque`。
- **曲线点数上限**：`plot_t` 与 6 路通道 `deque(maxlen=plot_max_points)` 固定长度，界面运行越久也不会越画越慢。

## 5. 4 人目录职责与禁止私改接口

| 负责人 | 负责目录/文件 | 主要接口契约（改动需全组评审） |
| --- | --- | --- |
| A | `firmware/`；协议真实性确认（配合 C 改 `protocol` 配置） | `bsp_adapter.h` 函数签名；与上位机约定的命令字节、数据行格式、状态回复文本 |
| B | `algorithm/` | `RawSegment`、`Segmenter.push/reset/state`、`Preprocessor.transform/from_model_config`、`build_cnn_model(config)`、`compute_metrics` |
| C | `host/`（含 `ui/`）真实串口与界面适配 | `BaseTransport`（open/close/write/read/is_open）、`ProtocolParser.feed`、`build_*_command` 返回值 `bytes`、`AppController` 公开方法与信号 |
| D | `runtime/`、`tests/`、跨模块联调 | `BaseClassifier.predict`、`OnlineEngine`（feed_sample/start/stop/process_segment/回调）、`DataRecorder`、`validate_dataset` |
| 公共 | `common/types.py`、`common/config.py`、`common/errors.py`、`configs/classes.json` | `SensorSample`、`Prediction`、`ParseResult` 字段名与顺序；类别 label/id/display_name 映射（只能集中在 `classes.json` 改） |

**特别强调**：离线训练数据切片和在线实时推理必须调用同一个 `Segmenter`；离线特征与在线输入必须调用同一个 `Preprocessor`，禁止在训练脚本里另写一套滤波或归一化。

## 6. 后续迁移到 Qt Designer `.ui` + PyUIC 的方式

当前界面全部用 Python 代码构建，开箱即用。若 C 后续改用 Qt Designer：

1. 安装 Qt 工具包后在 Designer 中按 `MainWindow` 的分组设计 `.ui` 文件（如 `host/ui/main_window.ui`），控件的 `objectName` 沿用现有命名（如 `open_btn`、`start_acq_btn`、`waveform` 占位控件提升为自定义类或保留 pyqtgraph 布局容器）。
2. 用 PyQt5 自带工具编译生成纯 Python 文件（**生成物不要手改**）：
   ```powershell
   pyuic5 host/ui/main_window.ui -o host/ui/ui_main_window.py
   ```
   或在运行时用 `PyQt5.uic.loadUi()` 动态加载。
3. 保留 `host/ui/main_window.py` 中的 `MainWindow` 类作为**逻辑封装层**：在 `__init__` 中调用 `self.ui = Ui_MainWindow(); self.ui.setupUi(self)`，然后把现有 `_connect_signals()` 中的控件引用改为 `self.ui.open_btn` 等，把 `SixChannelPlot` 作为占位 widget 的布局子项加入。
4. **禁止**把串口读取或模型加载逻辑写进自动生成的 `ui_main_window.py`；业务仍然走 `AppController`。改完后必须重跑 `tests/test_smoke_gui_pipeline.py`。
