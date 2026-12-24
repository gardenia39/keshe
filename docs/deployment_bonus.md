# 额外加分项一：手势识别算法部署到 STM32F429 的技术路线

> 本文只写技术路线、前置条件与验收清单。**当前工程没有训练好的模型权重，也没有生成任何 X-CUBE-AI 工程文件或 C 数组权重文件**——伪造的 X-CUBE-AI 输出文件没有任何验收价值，必须在模型训练完成后用真实工具链生成。

## 1. 可行性前提与算力约束

STM32F429（Cortex-M4F，最高 168 MHz，通常带 192KB+64KB CCM SRAM，外部 SDRAM 需另行驱动）没有 GPU/NPU，因此只能走**小模型 + 定点 INT8 量化**路线：

- 模型结构：`algorithm/models.py` 已按嵌入式友好原则设计为 4 个轻量卷积块（通道 `16→32→64→64`）+ **全局平均池化 `AdaptiveAvgPool1d(1)`（GAP）** + 小全连接分类头。GAP 消除了巨大的 Flatten 全连接矩阵，4 次池化后特征长度从 `128` 缩到 `8`，全连接层只有 `64 × num_classes` 个权重，非常适合 X-CUBE-AI。
- **不要采用**课件示例中可能造成 `Conv1d(1, 64, ...)` 通道理解错误或巨型 `Flatten + Linear` 的结构。
- 必须确认 F429 板子上实际可用的 RAM 和 Flash 大小（取决于板载芯片具体型号如 STM32F429IGT6 / ZIT6 与外部 SDRAM 是否启用），先用 X-CUBE-AI 的内存评估报表（RAM peak / Flash size）确认能放下再烧录。

## 2. 推荐部署流水线

```text
1) PC 训练得到真实 best.pt（PyTorch）
      |
      v
2) 冻结归一化参数 mean/std 与预处理方式（Offline/Online 同一 Preprocessor）
   导出 ONNX：torch.onnx.export(model.eval(), dummy=(1,8,128), opset_version=...)
      |
      v
3) PC 端先跑 ONNX Runtime 推理验证：与 PyTorch 对同一批验证集样本输出一致
      |
      v
4) STM32CubeMX 集成 X-CUBE-AI：
   - 分析 .onnx 网络 -> 查看算子兼容性、MACCs、RAM/Flash 峰值
   - 用训练集代表性样本（与 MCU 实际输入预处理一致）做 PTQ INT8 校准
   - 或评估 QAT（量化感知训练）降低量化掉点
      |
      v
5) 生成 network.c / network_data.c / network.h 等（这部分留给工具链在真实工程生成）
      |
      v
6) MCU 集成方式二选一：
   方案 A（推荐先做 PC 预处理对齐版）：MPU6050 原始帧仍发 PC，同时本地缓存环形缓冲
           -> 分段触发 -> MCU 本地复现同样的通道构造+重采样+归一化 -> 调 aiRun 网络
   方案 B（更简单一致）：预处理和推理全部在 MCU 做，把 mean/std、seq_len=128
           固化进固件 C 代码，并确保 C 插值/低通与 Python Preprocessor 数值对齐
      |
      v
7) 串口输出带 source="stm32" 的识别结果帧 -> 上位机解析 -> Prediction.source="stm32"
```

### 算子与导出核对要点（B 与 A 协作）

- `BatchNorm1d` 在 `.eval()` 下会折叠进卷积权重（X-CUBE-AI 支持 BN，但导出前确保已调用 `.eval()`，避免训练态 running stats 未更新问题）。
- `AdaptiveAvgPool1d(1)` 导出为 ONNX 的 `GlobalAveragePool` 或固定 `ReduceMean`：需在目标 X-CUBE-AI 版本上验证 `GlobalAveragePool` 对 3D 输入 `(N, C, L)` 的支持；若不支持，改为固定 `kernel_size=seq_len//16` 的 `AvgPool1d` 或显式 `ReduceMean` 后用工具链重新分析。相关源码中已标 `CONFIRM` 类型 TODO。
- `Conv1d` 在 PyTorch 内部以 2D 卷积实现，ONNX 导出后是 2D Conv（高为 1），X-CUBE-AI 原生支持 2D Conv INT8；导出时必须核对 `padding=2`（`SAME` 填充）与 stride 在算子分析中无报错。
- opset 版本不要盲选最新，先查所用 CubeMX / X-CUBE-AI 版本官方支持的 ONNX opset 列表（常用 11～13，以实际安装版本手册为准）。

### 预处理一致性的坑（重点）

Python `Preprocessor` 做了线性插值重采样到 128 点、通道模长拼接、按通道 `(x-mean)/std` 归一化：

1. **训练与 PC 推理**：已经统一走 `algorithm/preprocessing.py`。
2. **MCU 推理**：若 MCU 端用 C 重新实现重采样和归一化，必须保证与 Python 使用**完全相同的 mean/std、通道顺序和重采样坐标定义**（`np.linspace(0,1,n)` 端点对齐线性插值 vs 简单最近邻下采样会产生明显差异，最好在训练导出阶段就改用与 C 一致的插值公式）。
3. 另一种工程技巧是把每通道缩放 `1/std` 折进第一层 Conv1d 权重和偏置（同时把 `(x*scale)` 后减均值项折进偏置），让 MCU 只需提供原始量纲通道，减少浮点计算和误差来源；采用此方法时需重跑 PC 端数值等价测试验证。

## 3. 与上位机 `Prediction.source` 的衔接

`common/types.py` 的 `Prediction.source` 已预留三个取值：

- `"mock"`：`MockClassifier` 输出，主界面橙色徽标提示“模拟识别”。
- `"pc"`：`TorchCNNClassifier` 在 PC 端用真实权重推理。
- `"stm32"`：预留给 MCU 端推理结果。当前骨架**尚未实现 MCU 端推理和对应的二进制/文本结果帧解析**（属于后续加分项实现任务）。实现时建议：
  1. 在固件侧新增一种与原始传感器数据行明确区分的结果帧（例如 `"预测: left_swipe 0.9123\n"` 或带命令字 `0xB0` 的帧），避免与六轴数据正则冲突；
  2. 在 `ProtocolParser` 中识别该结果帧并构造 `Prediction(label=..., display_name=..., confidence=..., probs=..., source="stm32", timestamp_ms=...)`（经回调或信号交给控制器与主界面）；
  3. 界面“来源”列与结果徽标据 `source` 显示 `stm32`，并保留 PC 模型同时运行的对比模式以便验收测试。

## 4. 验收测试清单（部署完成判据）

只有全部通过实测并记录原始日志，才能在课程报告中写部署成功：

- [ ] **算子分析通过**：X-CUBE-AI 报告无未支持算子、无内部自动替换导致的精度异常警告，记录工具链版本、RAM 峰值、Flash 占用和 MACCs。
- [ ] **PyTorch vs ONNX 一致性**：在未量化 FP32 下，对同一批（至少覆盖 6 类各 50 个）验证窗口输入，ONNX Runtime 与 PyTorch 输出的类别一致率应为 100%，softmax 最大绝对概率差在约定阈值内（如 `< 1e-4`）。
- [ ] **PC FP32 vs MCU INT8 一致性**：通过串口向 MCU 发送同一组固定测试窗口（或直接调用 MCU 离线推理入口喂 C 数组），对比 MCU 输出与 PC FP32 输出的 top-1 标签一致率与每类混淆矩阵。INT8 量化允许轻微掉点，但**必须在测试集真实统计后填数，不能预设目标就当实测结果**。若掉点严重，换代表性校准集或 QAT。
- [ ] **端到端实时延迟**：从手势结束静默判定到 MCU 串口发出识别结果的总延迟满足交互要求（建议实测 P50/P95 延迟，目标 < 200 ms 量级），连续运行 10 分钟无内存泄漏、堆栈溢出或 HardFault。
- [ ] **抖动与拒识联调**：静止放置 5 分钟不误触发外部动作；`other` 类与低置信拒识规则在 MCU 端与 PC 端行为一致（置信度阈值和 `cooldown_ms` 使用同一配置来源）。
- [ ] **界面徽标准确**：切换为 MCU 推理时，界面来源显示 `stm32` 且模拟数据/模拟识别徽标熄灭；切回模拟器或 Mock 时徽标立即恢复橙色警告。

## 5. 额外加分项二：手势触发外部交互（PPT 翻页）简述

代码框架在 `runtime/interaction.py` 的 `InteractionController`：默认 `enabled=False`，`handle_prediction` 只做映射、冷却与日志提示，不发送任何键盘事件。真正接入 PPT 翻页（如 `left_swipe → prev_slide` 发送 `PageUp`，`right_swipe → next_slide` 发送 `PageDown`）属于 `IMPL/D` 待办：需引入经小组确认的按键库、增加人工启用开关与前台窗口确认机制（只在放映窗口或用户显式开启时生效），并且只处理 `source` 明确、非拒识的高置信标签。在完成安全确认前，本工程绝不自动操控电脑键盘鼠标。
