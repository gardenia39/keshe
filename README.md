# 基于 STM32F429 与 MPU6050 的手势识别系统

> 权威课程与硬件事实依据（请先阅读）：[docs/course_and_hardware_facts.md](docs/course_and_hardware_facts.md)。

本项目为课程设计工程。当前上位机**仅连接真实串口**（已删除内置模拟串口 `SimulatedTransport` 与 `simulator/` 模块及界面“传输模式”下拉框），在未训练出真实模型权重前界面分类器仍为带橙色警告徽标的 `MockClassifier` 占位。

### 安全红线（必须遵守）

- **DAPLink 的 U 盘（MSD，实测曾显示为 E 盘，盘符不固定）仅用于手动拖拽 `.hex` 烧录固件和查看 `DETAILS.TXT`。** 严禁把 U 盘当成传感器数据源读取数据文件，严禁程序自动往该盘写文件或自动升级 DAPLink 固件。数据走 USB 虚拟串口 **CDC**（2026-12-24 本机实测为 **COM3**，`VID=0x0D28` 十进制 `3368`、`PID=0x0204` 十进制 `516`；COM5/COM6 为蓝牙串口，非本项目数据源）。
- 插拔杜邦线、修改 I²C 或 UART 接线前，**先断电 / 拔掉 USB**；必须按排针丝印接线（`RX↔U_TX`、`TX↔U_RX` 交叉，所有设备 `GND` 共地），不得凭“第几针”盲插。确认电源跳帽，避免双电源倒灌。
- 打开串口默认**完全被动接收**，不会自动发“开始”命令；只有用户主动点击“开始采集/校准”或抓包工具显式传 `--send` 才会发送。
- `MockClassifier`（未加载真实模型权重时的占位分类器）结果在界面有明确橙色“模拟分类器”徽标，**严禁当作真实识别结果或硬件实测指标写进报告**。

> **重要声明（UNCONFIRMED）**
> - **2026-12-24 实物被动验证已确认**：DAPLink CDC 为 COM3，固件**波特率为 115200**，上电即自动连续发送纯 ASCII 行 `Acel: <ax> <ay> <az>    Gyro: <gx> <gy> <gz>\n`（6 个整数，无温度列，采样率约 10 Hz，详见 `docs/protocol.md` 第五节）。
> - **仍未确认**：固件控制命令（开始/结束/校准）格式。由于固件自发数据，真实串口默认工作在**只收不发**被动模式（点击开始/停止采集不往串口写命令字节，避免向未知固件盲发中文命令）。
> - 固件内部库类型、精确量程与传感器挂载 I2C 实例未读源码确认，算法继续使用原始 LSB 值。
> - 界面已**仅保留真实串口**（无内置模拟器选项）；未加载真实权重时 `MockClassifier` 结果均非真实模型识别，禁止写进报告当作模型准确率或硬件实测指标。

## 一、环境要求与 Windows PowerShell 启动命令

- 目标 Python 版本：**3.10～3.13**（Windows 10/11 + PowerShell；已在 Python 3.13.5 下跑通全部测试）。
- 依赖文件说明（四个文件互不冲突，按组员需要选）：
  - `requirements-core.txt`：只跑界面和串口的最小依赖（`PyQt5`、`pyserial`、`pyqtgraph`、`numpy`）；
  - `requirements-train.txt`：核心依赖 + 模型训练依赖（`torch`、`scikit-learn`、`matplotlib`）；
  - `requirements-dev.txt`：核心依赖 + 测试与打包工具（`pytest`、`pyinstaller`）；
  - **`requirements.txt`（推荐组员一键安装）**：包含以上全部依赖，一个文件配齐环境。
- **重要：不要往系统 Python / Anaconda 里装包**。创建**干净的虚拟环境**（不要加 `--system-site-packages`，避免和本机 Anaconda 里的包混用导致版本错位），并用虚拟环境自带的 python 执行 pip。

### 小组成员一键配置环境（推荐）

```powershell
# 1. 进入项目目录
cd gesture_recognition

# 2. 创建干净虚拟环境并激活（若 py 命令不可用可换成 python）
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
# 若 PowerShell 提示脚本执行策略受限，仅对当前窗口临时放行：
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. 升级 pip 并一键安装全部依赖（安装位置为 .venv\Lib\site-packages）
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 若只想先装 CPU 版 PyTorch 减少下载体积，可先单独装 torch 再跑上面那行（二选一即可）：
# python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. 运行自动化测试
python -m pytest tests -v

# 5. 启动上位机（默认先显示登录窗口；跳过登录用 --skip-login）
python -m host
```

### 不激活 venv 的稳妥写法（防误装到系统环境）

如果担心忘记 `Activate.ps1` 导致 `pip` 装进 Anaconda，可以直接写虚拟环境里的解释器路径，效果完全一样且绝不会动系统环境：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\python.exe -m host
```

验证模型前向/反向维度（需已安装 torch）：

```powershell
.\.venv\Scripts\python.exe -m algorithm.train --dry-run
```

### 真实串口模式操作步骤与登录账号

- 本地登录账号：用户名 `admin`，密码 `123456`（**仅限课设本地演示**，明文校验见 `host/ui/login_window.py` 的安全改进标注）；调试时可用 `python -m host --skip-login` 跳过登录。
- 确认 DAPLink 与开发板已按丝印接好线并上电，关闭其他串口助手。登录成功后，在“1. 真实串口连接与参数”确认串口为 **COM3**（界面会按 `VID 0x0D28 / PID 0x0204` 自动预选并提示“已识别到 DAPLink 串口”）、波特率 **115200**，点击 **打开连接**。
- 预期现象：目标板固件上电自发数据，因此打开连接后 6 行波形（每通道独立纵轴）即开始滚动，累计样本数与估算频率上升（约 10 Hz）；若 5 秒收到 0 字节，状态栏会出现黄色提示（不弹窗）。
- 点击 **开始采集 / 停止采集**：在当前被动接收模式（`real_serial_auto_send_commands=false`）下只控制本地在线识别引擎的启停，**不向串口写入命令字节**；因固件持续自发数据，停止本地采集后曲线仍会继续随串口新样本刷新。若后续确认了命令协议并开启该开关，按钮才会发送配置的开始/停止命令。
- 若尚未训练出真实权重，识别区由 `MockClassifier` 占位并显示橙色警告徽标（离线文件识别会拒绝输出结果）；训练导出 `model_config.json` 后会自动加载真实模型。
- 点击 **关闭连接** 或窗口右上角 **关闭**，后台读取线程会按顺序退出并释放 COM 口。

## 二、真机联调（第一阶段：只读枚举与被动抓包，不发命令）

在 Windows PowerShell 中（进入项目目录，先确保串口助手等其他程序**没有占用 COM3**）：

```powershell
cd gesture_recognition
.\.venv\Scripts\Activate.ps1
# 若直接双击或命令行终端中文乱码，可先执行：chcp 65001

# 1. 只读枚举串口（绝不打开任何端口），确认 DAPLink 被标为 RECOMMENDED_DAPLINK
python tools/list_serial_ports.py

# 2. 完全被动抓包：分别试 921600 与 115200，每次 10 秒；不传 --send 就一个字节都不发
python tools/raw_serial_capture.py --port COM3 --baud 921600 --duration 10 --out logs/test_921600
python tools/raw_serial_capture.py --port COM3 --baud 115200 --duration 10 --out logs/test_115200
```

- 每次生成 `logs/*.bin`（原始字节原样写入，一字节不改）和 `logs/*.txt`（分段 HEX + 指定编码解码文本）。`logs/` 已加入 `.gitignore`。
- 若提示“串口已打开但 0 字节到达”：这不代表波特率一定错，优先检查目标板供电、SWD/UART 接线、`TX↔U_RX` 交叉与共地、以及固件是否需要先收到“开始”命令才输出。此时再视情况决定是否需要显式测试 `--send "开始" --send-encoding utf-8 --send-suffix \n`（**拿到首轮抓包结果后再做，不要盲发**）。
- 确认首轮原始字节后，也可启动 PyQt5 界面在“真实串口”模式下观察新增的“原始接收监视”区：支持 ASCII/HEX、UTF-8/GBK 切换、“只显示解析后的传感器数据”开关与字节/行速率统计；打开真实串口 5 秒 0 字节会在状态栏给出黄色提示（不弹窗）。

## 三、真实硬件接入时需要改的 5 个位置

完成以下修改前，实物数据链路始终视为“未在实物验证”：

1. **数据行正则与状态行规则**：`configs/app_config.json` 中 `protocol.sample_regex`（及 `host/protocol_parser.py` 的 `DEFAULT_SAMPLE_PATTERN`、`DEFAULT_STATUS_PREFIXES`）。先用串口助手抓取至少 1000 行真实原始日志（含 HEX）核对。
2. **波特率与串口参数**：`configs/app_config.json` 的 `serial.baudrate`（115200 与 921600 二选一或按老师要求），以及主界面“波特率”下拉框当前值；真实串口 8N1 参数在 `host/serial_transport.py`。
3. **中文命令文本、行尾符与编码**：`configs/app_config.json` 的 `protocol` 段（`start_command`/`stop_command`/`calibrate_command`/`line_ending`/`encoding`），统一发送封装在 `host/protocol_parser.py` 的 `build_start_command()` / `build_stop_command()` / `build_calibrate_command()`；主界面也可临时切换 UTF-8 / GBK。固件侧对应 `firmware/app/comm_protocol.h/.c`。
4. **固件硬件适配与引脚/协议真实性**：在 Keil 工程中实现 `firmware/app/bsp_adapter.h` 声明的函数（见 `firmware/README.md`），核对 PB10/PB11 还是 PB6/PB7、I²C 地址、量程灵敏度（`mpu6050_app.c`）。若老师给定固定二进制协议或帧头+CRC，不得擅改，应同步修改 `comm_protocol.c` 与上位机解析器。
5. **切换真实识别模型（已支持自动加载，无需手改代码）**：运行 `python -m algorithm.train` 训练完成后会自动生成 `models/cnn1d_<时间戳>.pt` 和 `configs/model_config.json`（内含训练集统计的 `mean/std`、类别顺序和分段参数）。主界面启动时会自动尝试加载该配置切换为 `TorchCNNClassifier`；训练中途想立即使用新模型，点击识别区的 **“加载/刷新真实模型”** 按钮即可热加载，无需重启界面。未加载真实权重时，离线文件识别会明确提示“模型文件未就绪”，不会输出假结果。

### 真实模型离线训练与加载（已实现并测试）

```powershell
# 1. 先运行质检脚本检查 data/raw 下的 CSV 与同名 .json 是否合法
.\.venv\Scripts\python.exe -m runtime.dataset_validator --data-dir data/raw

# 2. 执行训练（默认 data/raw -> 输出到 models/ 并自动写 configs/model_config.json）
.\.venv\Scripts\python.exe -m algorithm.train --data-dir data/raw --epochs 30 --batch-size 32
```

数据与防泄漏约定：

- 每条录制 CSV 必须带同名 `.json`（界面 `DataRecorder` 自动写出，含 `gesture_label`、`subject_id`、`batch_id`、`transport_mode`），标签必须在 `configs/classes.json` 中。
- **模拟器录制的数据默认不混入训练**：sidecar 中 `transport_mode == "simulator"` 的文件会被自动剔除并计数（仅调试时显式加 `--allow-synthetic` 放行）。
- **防窗口泄漏**：默认 `group_by: "session"` 按录制文件分组，再用标签分层划分训练/验证集，同一文件切出的相邻片段绝不会同时出现在训练集和验证集；单受试者也能安全划分。每个目标类别建议至少录 **3～5 个独立文件**，否则某些类别进不了验证集（会在日志和 `stats.warnings` 中如实报告）。
- **切窗与预处理一致性**：离线切窗用与在线完全相同的 `Segmenter` 类与 `segmenter` 参数；若某个文件未被分段器捕获且 `fallback_whole_trial=true`，用整试次兜底并在日志单独计数（若日志显示大量走兜底，说明 `energy_threshold` 相对真实动作偏高，需要按实测定阈值）。
- **归一化参数**：`mean/std` 只用训练集分段计算，验证/测试段只做变换；在线 `OnlineEngine` 也直接复用真实分类器的 `preprocessor` 和 `segmenter` 配置，避免训练/在线分布不一致。
- **真实指标产物**：训练结束后在 `models/` 下生成 best-val 权重、`<model_version>_val_metrics.json`、`<model_version>_val_confusion_matrix.png` 与配置快照，并自动在 `models/README.md` 追加登记行；写入 `configs/model_config.json` 前自动备份旧文件。

## 四、小组 Git 协作规则（A / B / C / D）

| 负责人 | 主责范围 | 建议分支前缀 |
| --- | --- | --- |
| A | 硬件与 STM32 固件：`firmware/`、硬件协议真实性、引脚/波特率确认 | `feat/A-firmware` |
| B | 识别算法：`algorithm/`、预处理、分段、特征、模型、训练与评估 | `feat/B-algorithm` |
| C | 上位机与 Qt 界面：`host/`、串口收发、解析器接入、界面、PyInstaller 打包 | `feat/C-host` |
| D | 数据工程、在线引擎与集成：`runtime/`、数据记录与质检、在线流水线、联调测试 | `feat/D-runtime` |

1. **接口契约不许私改**：`common/types.py`（`SensorSample`/`Prediction`/`ParseResult`）、`BaseClassifier.predict`、`Segmenter.push`/`RawSegment`、`Preprocessor.transform`、`AppController` 公开方法和信号、配置文件字段名如需变更，必须先在群里提出并同步修改 `docs/interfaces.md`，经相关负责人同意后再合入。
2. 从最新主分支拉个人分支；合并回主分支前**必须在本地跑 `pytest tests` 全绿**，涉及协议/界面改动还要人工跑一次模拟模式“开始→识别→停止→关闭”。
3. **严禁提交虚假指标**：README、报告、评估脚本中不得写未经真实运行的准确率、F1、丢包率。测试或硬件实测没跑就写明未运行。
4. **`models/` 保护规则**：不要覆盖已验证稳定的模型权重文件！新训练的模型用新文件名（含日期或版本号），`models/README.md` 登记版本、训练数据划分与真实评估结果。权重默认被 `.gitignore` 忽略，通过小组网盘/Release 共享。
5. `data/raw/*.csv` 与 `*.json` 原始采集数据不提交 Git；录制的模拟数据如用于算法单元测试，必须放在单独测试目录或明确标注 synthetic，绝不混入真实训练集。

## 五、本次生成时的实际验证情况

- **2026-12-24 环境完善实测记录**：
  - 已用 `.\.venv\Scripts\python.exe -m pip` 向项目 `.venv` 安装 `torch 2.16.0+cpu`、`scikit-learn 1.10.0`、`pyinstaller 6.22.3` 及其子依赖；pip 日志确认对 `D:\Anaconda` 中的包全部跳过卸载/覆盖（系统环境未改动，实测 `D:\Anaconda\Lib\site-packages` 下无新增 `torch`/`scikit-learn`）。
  - 本机 `.venv` 创建时带有 `--system-site-packages`（`include-system-site-packages = true`），因此 `PyQt5`、`numpy`、`matplotlib`、`scipy` 直接复用系统已有包而不重复安装；组员新建环境建议用不带 `--system-site-packages` 的普通 `python -m venv .venv`，一键装根目录 `requirements.txt` 即可全部齐备。
  - pip 输出的 `sklearn-compat 0.1.3 requires scikit-learn<1.7` 警告来自系统 Anaconda 自带包（本项目代码不导入 `sklearn_compat`），实测 4 种 sklearn 分类器 `fit`、混淆矩阵图绘制均正常。
  - `python -m algorithm.train --dry-run` 已实际运行通过：`(32, 8, 128) -> (32, 6)`，`backward_ok=True`。
  - 离线训练流水线与自动加载已补全：数据读取/模拟器默认剔除/Segmenter 切窗与整段兜底、按组分层无泄漏划分、仅训练集 `mean/std` 统计（单测验证修改验证集不影响 `mean`）、权重与 `model_config.json` 导出与自动备份、`TorchCNNClassifier` 加载与 `class_labels` 映射、GUI 启动自动加载/坏配置回退 Mock/按钮热加载/真实模型离线 CSV 分段识别均已用临时合成数据跑通单测。**测试中的模拟数据仅验证代码链路，不代表真实手势准确率**；真实模型指标必须等真机采集数据训练后再填。
  - **2026-12-25 仅保留真实串口变更**：已删除 `simulator/` 目录与 `SimulatedTransport`，移除界面“内置模拟器/传输模式”下拉框、控制器模拟分支及 `app_config.json` 的 `simulator` 段；无硬件测试改为用 `monkeypatch` 注入假 `PySerialTransport` 跑真实串口端到端流程。最新全量 `pytest` 实测 **33 passed**。
- **2026-12-24 协议与硬件增量更新实测记录**：
  - 无硬件测试：`python -m pytest tests` 实测 **22 passed**（在原 14 项基础上新增乱码字节容错、浮点与整行锚定正则、温度不二次换算、模拟端口对象枚举过滤与只读不打开验证、假串口抓包 `.bin` 字节完全一致与默认零发送/E盘拦截、UI 自动预选蓝牙提示与原始监视切换、5 秒 0 字节黄色提示）。
  - 真机只读动作：实际运行 `tools/list_serial_ports.py`，枚举到 `COM3`（VID `0x0D28` 十进制 3368 / PID `0x0204` 十进制 516，标记 `RECOMMENDED_DAPLINK`）与蓝牙 `COM5`/`COM6`（标记 `BLUETOOTH_IGNORE`）；枚举过程未打开任何串口。
  - **尚未做**：本轮未对 COM3 做打开抓包、未发送任何串口字节、未读写 DAPLink MSD 盘、未在 Keil 编译烧录固件。
- 运行环境（初次骨架生成时）：本机 Windows，项目内 `.venv`（基于 Anaconda Python **3.13.5** 创建并补装 pyserial、pyqtgraph；PyQt5/pytest/numpy 来自原环境）。
- **已实际运行通过**：`python -m pytest tests -v`，共 **14 passed**（覆盖增量解析器整行/逐字节/随机小块/中文多字节跨包/GBK/状态行与坏行/超长行保护/CRLF、模拟器未开始-开始-停止与不规则切片、分段器状态机、在线引擎低置信拒识/冷却/线程启停、离屏 Qt 界面端到端开始-曲线-模拟识别历史-停止-关闭）。另实测了 `DataRecorder` 写 CSV+JSON 与 `dataset_validator` 只读质检、`TorchCNNClassifier` 缺权重抛 `ModelNotReadyError`、`InteractionController` 默认不触发外部控制。
- **未运行/未通过项（如实说明）**：
  - （初次骨架生成时 `.venv` 未安装 PyTorch，`--dry-run` 跳过；**2026-12-24 已安装 PyTorch CPU 版并实测 `--dry-run` 通过**，见上方最新记录。）
  - 真实 STM32 固件未在 Keil / 目标板编译或烧录验证；已实际运行宿主机 MinGW GCC 15.1.0 语法检查 `gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only -Ifirmware/app`（对全部 4 个 `.c` 文件），**结果通过（0 错误 0 警告），但这不等于 Keil 目标板编译通过**。
  - 未连接真实开发板，所有硬件协议、引脚、波特率、编码仍为 `UNCONFIRMED`。真实模型识别准确率/F1 **未评估、无数据**。
- 若 Windows 终端直接打印中文出现乱码，可在 PowerShell 先执行 `chcp 65001` 切换 UTF-8 代码页；这不影响 Qt 界面内中文显示。


### 波形显示区说明（仅影响绘图，不改原始数据）

- **每通道独立纵轴**：6 个通道上下分行显示，共享同一个相对时间 X 轴，各自纵轴自适应缩放，避免加速度上万 LSB 的量级把陀螺仪几十 LSB 的变化压平。
- **显示模式下拉框**：
  - `去基线偏移 (LSB)`（默认）：每个通道减去当前窗口的中位数基线，去掉重力/安装姿态的静态直流分量，突出动作变化；若把截图放进报告，请如实注明“去基线偏移显示”。
  - `原始数值 (LSB)`：直接画原始 LSB 值（仍按通道独立纵轴显示）。
  - `归一化 (z-score)`：按各通道窗口均值和标准差归一化，便于比较波形形状。
  - 三种模式**只改变屏幕曲线画法**，写入 `data/raw` 的 CSV 和输入模型的数据始终是未改动的原始 LSB。
- **横轴非负与缩放**：每次连接或“清空曲线”后固定首个样本为 `t=0` 零点，历史点横坐标不随新样本滑动；勾选“自动跟随时间”（默认）时只画最近 `ui.plot_window_s`（默认 20）秒且左边界 `>= 0`。一旦鼠标滚轮缩放或拖动平移，会自动取消“自动跟随时间”固定当前视角方便观察细节，重新勾选即恢复跟随。
