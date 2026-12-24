# TODO 任务分配清单（自动扫描源码生成）

> 本文件由脚本扫描项目内 `.py/.c/.h/.md` 中符合统一格式的标记自动生成。格式：
> `TODO(<CONFIRM|IMPL|TUNE>/<负责人>): <要补什么> | 输入: <依赖材料> | 输出: <修改位置> | 验收: <验收判据>`
>
> 共扫描到 **24** 条严格格式 TODO。多人协作任务（如负责人 `A,C`）会同时出现在对应每位负责人分组下，合并前请与协作人同步，避免重复改同一处。

## 当前优先确认的硬件/协议事实（更新于 2026-12-24，距 12-30 12:00 截止需优先打通）

> 完整事实依据见 `docs/course_and_hardware_facts.md`（已合入 2026-12-24 COM3 实测）。
> **已确认**：DAPLink USB 枚举与 `DETAILS.TXT` 正常；DAPLink CDC 串口为 **COM3**（`VID=0x0D28` 十进制 `3368`、`PID=0x0204` 十进制 `516`），COM5/COM6 为蓝牙串口非项目端口；上位机已实现 VID/PID 自动预选、被动抓包工具与乱码容错。
> 以下 5 项仍为外部未确认事实（`UNCONFIRMED`），请 A 牵头、C/D 配合拿证据确认，未确认前不得对外宣称硬件链路已打通：

1. **MPU6050 的 I²C 引脚、I2C 外设实例与器件地址**：究竟是指导书的 PB10(SCL)/PB11(SDA)（通常对应 I2C2）还是课件的 PB6(SCL)/PB7(SDA)（通常对应 I2C1），AD0 接高还是接地（`0x68` 还是 `0x69`）。**需要证据**：开发板原理图 MPU6050 部分截图、老师确认回复，以及现有工程 I²C 初始化代码（确认库 HAL 还是 SPL 以及 `bsp_i2c_*` 适配层的地址移位约定）。
2. **开发板排针 RX/TX 对应的 MCU USART/GPIO 与实际波特率**：DAPLink 侧已确认为 COM3，但开发板排针 `RX/TX` 对应哪组 USART 哪两个 GPIO 仍未知（禁止默认 PA9/PA10），波特率是 `921600` 还是 `115200`（或其他）也未实测确认。**需要证据**：用 `python tools/raw_serial_capture.py --port COM3 --baud 921600 --duration 10 --out logs/test_921600`（及 115200）被动抓取的 `.bin`/`.txt` 原始日志，以及现有 `usart.c`/`main.c` 初始化代码或板子原理图/丝印。
3. **下位机固件库类型与基础工程模板**：使用 STM32 HAL 库、标准外设库（SPL）还是其他模板？**需要证据**：老师下发或现有 Keil 工程模板（或工程文件目录/工程包含头文件截图），以便把 `firmware/app/bsp_adapter.h` 的 6 个接口正确落到工程里，而不是猜接口。
4. **串口命令、换行与是否存在固定二进制协议**：老师是否强制规定帧头+CRC 等固定协议？若无，中文命令“开始/结束/校准”、状态回复“正在采集/结束采集”及行尾符（LF `\n` 还是 CRLF `\r\n`）是否被下位机接受？**需要证据**：老师协议说明/课件原文确认，或现有固件串口收发与命令判断源码片段，外加用串口助手以 HEX 发送 UTF-8/GBK、不同换行组合命令后下位机回包的实测记录。
5. **实物数据行真实格式、中文编码（UTF-8/GBK）及供电/串口排针核对**：数据行字段顺序、标签文字、温度小数位数是否与默认正则一致，中文是 UTF-8 还是 GBK（Keil 源文件常为 GBK/ANSI）；同时核对开发板供电（MPU6050 用 3.3V）、GND 共地、无双电源倒灌、SWD 下载口与数据串口排针位置。**需要证据**：串口助手连续采集保存的 **1000 行原始日志（文本 + HEX 各一份）**、开发板排针/电源跳线实物照片。

---

## 任务统计速览

| 负责人 | CONFIRM | IMPL | TUNE | 合计（含协作任务） |
| --- | --- | --- | --- | --- |
| A | 6 | 1 | 1 | 8 |
| B | 2 | 4 | 6 | 12 |
| C | 3 | 3 | 0 | 6 |
| D | 0 | 5 | 1 | 6 |

## 负责人 A

### CONFIRM（外部事实确认：最先做，决定协议/引脚/编码默认值）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T002 | CONFIRM | `algorithm/models.py` L21 | 核对导出 ONNX/嵌入式模型算子是否被 X-CUBE-AI 或 STM32 工具链支持 | 协作人：B；所需输入：训练导出的 ONNX 模型与目标 STM32Cube.AI 版本支持算子列表 | 模型在目标工具链成功转换且无未支持算子，必要时将 BatchNorm 融合进 Conv1d 并用固定窗口平均池化替代 AdaptiveAvgPool1d |
| T011 | CONFIRM | `firmware/app/bsp_adapter.h` L19 | 核对原理图、任务指导书与 CubeMX 中的 MPU6050 I2C 引脚和实例 | 所需输入：板卡原理图、任务指导书、CubeMX 配置截图 | 原理图引脚、I2C 外设编号、AF 复用与实测总线扫描一致 |
| T013 | CONFIRM | `firmware/app/bsp_adapter.h` L22 | 确认实物串口波特率并与上位机 serial.baudrate 对齐 | 协作人：C；所需输入：课件串口参数、Keil 串口初始化代码、上位机联调结果 | 开始与停止命令无乱码、100 Hz 连续数据行无明显丢行或帧错误 |
| T014 | CONFIRM | `firmware/app/comm_protocol.h` L13 | 确认串口命令文本、数据行格式、状态回复、行尾与 UTF-8/GBK 编码 | 协作人：C；所需输入：老师正式协议说明或固定协议文件、上位机 protocol_parser.py 与 app_config.json | 固件与上位机连续双向收发测试通过，已知命令、中文标签、负数和温度解析无歧义 |
| T015 | CONFIRM | `firmware/app/mpu6050_app.h` L31 | 确认加速度与陀螺仪量程配置值及对应灵敏度系数 | 所需输入：实物量程需求、MPU6050 数据手册灵敏度表、mpu6050_set_ranges 实配值 | 静态放置时加速度模长按所选 LSB/g 换算约为 1g，已知转速下陀螺仪换算无倍率错误 |
| T019 | CONFIRM | `host/protocol_parser.py` L10 | 确认实物固件数据行的准确正则、中文命令文本与 UTF-8/GBK 编码 | 协作人：C；所需输入：串口助手保存的原始日志(含HEX)与固件源码 | 实物连续采集1000行，状态行不误判为样本，误解析和丢行有统计且符合要求 |

### IMPL（具体实现补全：写代码/适配/打包）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T012 | IMPL | `firmware/app/bsp_adapter.h` L20 | 确认工程使用 HAL 库还是标准外设库并实现全部 bsp_adapter 函数 | 所需输入：Keil 工程现有库文件、stm32f4xx_hal_conf.h 或标准库外设驱动 | 六个 bsp 函数在 Keil 下链接无未定义符号，I2C 读写与毫秒时基实测正常 |

### TUNE（算法参数与实验调优：需真实数据统计依据）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T016 | TUNE | `firmware/app/sensor_service.c` L150 | 调整静止零偏收敛的方差或极差判据与目标帧数 | 所需输入：实物静止时 100 Hz 下至少 30 s 的六轴原始数据 | 正常静止放置收敛率满足要求，轻触桌面或手扶模块时不误判为零偏稳定 |

## 负责人 B

### CONFIRM（外部事实确认：最先做，决定协议/引脚/编码默认值）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T002 | CONFIRM | `algorithm/models.py` L21 | 核对导出 ONNX/嵌入式模型算子是否被 X-CUBE-AI 或 STM32 工具链支持 | 协作人：A；所需输入：训练导出的 ONNX 模型与目标 STM32Cube.AI 版本支持算子列表 | 模型在目标工具链成功转换且无未支持算子，必要时将 BatchNorm 融合进 Conv1d 并用固定窗口平均池化替代 AdaptiveAvgPool1d |
| T022 | CONFIRM | `runtime/classifier.py` L91 | 核对预处理器 mean/std、通道顺序、重采样与训练时完全一致，以及 BatchNorm 融合算子在推理端的表现 | 所需输入：训练时保存的归一化统计量与模型导出配置 | 同一验证集片段离线训练脚本与 TorchCNNClassifier 输出的 softmax 概率误差 < 1e-4 |

### IMPL（具体实现补全：写代码/适配/打包）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T001 | IMPL | `algorithm/dataset.py` L93 | 补充按标签分层的多受试者/多 session 划分并解析采集元数据 | 协作人：D；所需输入：采集 manifest（subject_id、session_id、label、起止时间） | 训练集与测试集无交集分组且各类标签在条件允许时均有覆盖 |
| T003 | IMPL | `algorithm/preprocessing.py` L37 | 从训练集所有窗口计算逐通道 mean/std 并写回 model_config.json | 所需输入：group_split 划分后的训练集预处理前窗口张量 | 训练与在线推理加载同一组 mean/std 且长度等于 in_channels，验证/测试集不参与统计 |
| T009 | IMPL | `algorithm/train.py` L26 | 实现离线数据按 Segmenter 切窗、标签映射、训练集 mean/std 统计及 group_split 加载器构造 | 协作人：D；所需输入：data_dir 下原始 CSV 与 manifest 标签/受试者元数据、load_model_config 配置 | 同一次采集的相邻窗口不跨训练/测试集，mean/std 仅由训练集统计得出且形状为 (in_channels,) |
| T021 | IMPL | `models/README.md` L6 | 训练完成后在此登记模型版本、训练数据批次、受试者划分与真实验证指标 | 所需输入：训练日志与混淆矩阵 | 指标可由对应评估脚本复现 |

### TUNE（算法参数与实验调优：需真实数据统计依据）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T004 | TUNE | `algorithm/preprocessing.py` L100 | 确定低通滤波器类型、截止频率以及离线零相位与在线因果滤波的一致性方案 | 所需输入：原始传感器频谱分析与在线分段延迟预算 | 离线训练与在线推理对同一窗口输出最大绝对误差小于约定阈值 |
| T005 | TUNE | `algorithm/segmenter.py` L45 | 用实物静态噪声与真实手势统计标定运动能量阈值及六轴基线偏离权重 | 所需输入：data/raw 下静态噪声与六类手势原始录制 | sigma 约 30 LSB 的静态噪声不误触发，目标手势触发召回率不低于 95% |
| T006 | TUNE | `algorithm/segmenter.py` L47 | 标定最短有效手势时长以过滤抖动和短促碰撞 | 所需输入：离线标注手势起止时间与短噪声片段时长分布 | 真实短手势不被误删且脉冲噪声被滤除 |
| T007 | TUNE | `algorithm/segmenter.py` L49 | 标定最长分段时长以匹配画圆等慢手势并限制缓存大小 | 所需输入：六类手势时长分布与模型 seq_len 重采样需求 | 超时长手势能强制切出且正常手势不被频繁截断 |
| T008 | TUNE | `algorithm/segmenter.py` L51 | 标定尾部静默判停时长以兼顾分段延迟与手势内短暂停顿 | 所需输入：手势内部停顿间隔与手势间静默间隔统计 | 单次手势不被内部停顿切碎且结束后 silence_ms 内闭合分段 |
| T024 | TUNE | `runtime/online_engine.py` L44 | 用验证集 ROC/拒识曲线标定在线置信度阈值与输出冷却时长 | 协作人：D；所需输入：B 的真实验证集混淆矩阵/每类置信度分布与目标误触率 | 在受试者独立测试集上统计误识别率与拒识率并达到小组约定指标（报告真实数值，不预设虚假指标） |

## 负责人 C

### CONFIRM（外部事实确认：最先做，决定协议/引脚/编码默认值）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T013 | CONFIRM | `firmware/app/bsp_adapter.h` L22 | 确认实物串口波特率并与上位机 serial.baudrate 对齐 | 协作人：A；所需输入：课件串口参数、Keil 串口初始化代码、上位机联调结果 | 开始与停止命令无乱码、100 Hz 连续数据行无明显丢行或帧错误 |
| T014 | CONFIRM | `firmware/app/comm_protocol.h` L13 | 确认串口命令文本、数据行格式、状态回复、行尾与 UTF-8/GBK 编码 | 协作人：A；所需输入：老师正式协议说明或固定协议文件、上位机 protocol_parser.py 与 app_config.json | 固件与上位机连续双向收发测试通过，已知命令、中文标签、负数和温度解析无歧义 |
| T019 | CONFIRM | `host/protocol_parser.py` L10 | 确认实物固件数据行的准确正则、中文命令文本与 UTF-8/GBK 编码 | 协作人：A；所需输入：串口助手保存的原始日志(含HEX)与固件源码 | 实物连续采集1000行，状态行不误判为样本，误解析和丢行有统计且符合要求 |

### IMPL（具体实现补全：写代码/适配/打包）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T017 | IMPL | `host/__main__.py` L12 | 配置 PyInstaller 单文件打包脚本与外部配置路径解析(避免打包后找不到 configs/classes.json) | 所需输入：冻结版本 config 需求(随 exe 同目录 configs 或内嵌资源) | 在未装 Python 的 Windows 10/11 机器上运行 exe，模拟模式登录、采集、波形与关闭均正常 |
| T018 | IMPL | `host/app_controller.py` L273 | 接入真实权重后支持长 CSV 滑动窗口多段投票与置信度聚合 | 协作人：D；所需输入：B 确认的分段窗口策略和已训练模型权重 | 对已标注验证文件能输出每段预测与整段汇总且指标可复现 |
| T020 | IMPL | `host/ui/login_window.py` L22 | 将明文演示口令替换为加盐哈希存储、失败次数限制与本地凭据文件权限保护 | 所需输入：指导老师对登录安全的要求 | 代码与配置中无明文密码，连续错误口令触发锁定或延时且正确口令可登录 |

### TUNE（算法参数与实验调优：需真实数据统计依据）

（当前扫描无该类型条目）

## 负责人 D

### CONFIRM（外部事实确认：最先做，决定协议/引脚/编码默认值）

（当前扫描无该类型条目）

### IMPL（具体实现补全：写代码/适配/打包）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T001 | IMPL | `algorithm/dataset.py` L93 | 补充按标签分层的多受试者/多 session 划分并解析采集元数据 | 协作人：B；所需输入：采集 manifest（subject_id、session_id、label、起止时间） | 训练集与测试集无交集分组且各类标签在条件允许时均有覆盖 |
| T009 | IMPL | `algorithm/train.py` L26 | 实现离线数据按 Segmenter 切窗、标签映射、训练集 mean/std 统计及 group_split 加载器构造 | 协作人：B；所需输入：data_dir 下原始 CSV 与 manifest 标签/受试者元数据、load_model_config 配置 | 同一次采集的相邻窗口不跨训练/测试集，mean/std 仅由训练集统计得出且形状为 (in_channels,) |
| T010 | IMPL | `data/raw/README.md` L6 | 制定原始数据目录命名规范并与采集元数据字段对齐 | 所需输入：B 的数据集读取约定 | validator 能扫描目录并输出完整质检报告 |
| T018 | IMPL | `host/app_controller.py` L273 | 接入真实权重后支持长 CSV 滑动窗口多段投票与置信度聚合 | 协作人：C；所需输入：B 确认的分段窗口策略和已训练模型权重 | 对已标注验证文件能输出每段预测与整段汇总且指标可复现 |
| T023 | IMPL | `runtime/interaction.py` L8 | 实现外部 PPT 翻页/键盘交互动作并增加显式安全确认与窗口焦点检查 | 所需输入：老师认可的交互动作清单与允许的按键库(如 pynput) | 默认 enabled=False 时绝不发送按键；启用后仅白名单标签在冷却期外触发且日志可追溯 |

### TUNE（算法参数与实验调优：需真实数据统计依据）

| 编号 | 类型 | 文件路径与大致行号 | 要补什么 | 依赖谁配合 | 验收标准 |
| --- | --- | --- | --- | --- | --- |
| T024 | TUNE | `runtime/online_engine.py` L44 | 用验证集 ROC/拒识曲线标定在线置信度阈值与输出冷却时长 | 协作人：B；所需输入：B 的真实验证集混淆矩阵/每类置信度分布与目标误触率 | 在受试者独立测试集上统计误识别率与拒识率并达到小组约定指标（报告真实数值，不预设虚假指标） |

---

## 附：完整输入/输出对照索引（按编号）

方便在表格之外快速查到“要改哪个函数/配置”：

| 编号 | 负责人 | 输出（完成后改哪个函数/配置） |
| --- | --- | --- |
| T001 | B,D | group_split 的分层逻辑与 dataset 索引构建 |
| T002 | A,B | build_cnn_model 网络结构或 ONNX 导出脚本 |
| T003 | B | Preprocessor 的 mean/std 参数及 configs/model_config.json |
| T004 | B | Preprocessor 的 lowpass_cutoff_hz 与 _lowpass 实现 |
| T005 | B | Segmenter 的 energy_threshold 参数与 configs 中的分段配置 |
| T006 | B | Segmenter 的 min_duration_ms 参数 |
| T007 | B | Segmenter 的 max_duration_ms 参数 |
| T008 | B | Segmenter 的 silence_ms 参数 |
| T009 | B,D | _prepare_loaders 返回的 train_loader、val_loader 与计算好的 mean/std |
| T010 | D | dataset_validator.py 与 recorder.py |
| T011 | A | bsp_i2c_* 适配实现中的 I2C 句柄与 GPIO 配置 |
| T012 | A | Keil 工程中的 bsp_adapter.c（本目录不生成该硬件相关文件） |
| T013 | A,C | Keil 串口初始化波特率（115200 或 921600）及上位机配置 |
| T014 | A,C | COMM_CMD_*、COMM_SAMPLE_FORMAT、COMM_STATUS_* 与行尾/编码设置 |
| T015 | A | MPU6050_*_FS_SEL_DEFAULT 与 MPU6050_*_SENSITIVITY_DEFAULT 宏 |
| T016 | A | SENSOR_SERVICE_CAL_MAX_VAR_ACCEL、SENSOR_SERVICE_CAL_MAX_VAR_GYRO 及 sensor_service_feed_calibration 判据 |
| T017 | C | packaging.spec 或 build_exe.ps1 及 common/config.py 的路径解析 |
| T018 | C,D | recognize_file() 的分段识别循环 |
| T019 | A,C | configs/app_config.json 的 protocol 段及 protocol_parser.py 默认正则/命令 |
| T020 | C | AuthService.verify 及凭据存储模块 |
| T021 | B | models/README.md 模型登记表 |
| T022 | B | model_config.json 的 mean/std 与 preprocessing.py |
| T023 | D | InteractionController._execute_action 与 requirements 说明 |
| T024 | B,D | configs/model_config.json 的 confidence_threshold 与 cooldown_ms |
