# STM32F429 + MPU6050 固件业务层说明

本目录提供 **纯 C99 业务逻辑 + BSP 硬件适配接口**：

- `app/bsp_adapter.h`：I2C 寄存器读写、UART 发送、毫秒时基与短延时接口（只声明，不含硬件实现）。
- `app/mpu6050_app.h/.c`：MPU6050 寄存器常量、WHO_AM_I 自检、唤醒/量程/DLPF/采样分频初始化、14 字节突发读取与量程灵敏度系数。
- `app/sensor_service.h/.c`：默认 100 Hz（10 ms）时间戳调度、温度换算（`raw/340.0 + 36.53`）、开机静止零偏估计与可选零偏扣除。
- `app/comm_protocol.h/.c`：逐字节行缓冲、超长丢弃计数、开始/结束/校准命令回调、课件 ASCII 风格中文标签数据行和状态回复。
- `app/app_state_machine.h/.c`：`INIT / IDLE / CALIBRATING / STREAMING / ERROR` 非阻塞状态机。

**重要声明：本代码尚未在 Keil（MDK-ARM / armcc 或 armclang）中编译，也未在 STM32F429 与 MPU6050 实物上验证。** 当前只完成宿主机 GCC 语法检查（并用宿主机模拟 BSP 做了逻辑自测），不能据此声称实物引脚、波特率、协议或时序已经正确。仓库中刻意不生成 Keil 工程文件（`.uvprojx` 等）、启动文件、`system_stm32*.c` 或时钟配置，这些必须使用你所在小组现有工程模板。所有业务源文件不包含 `stm32f4xx_hal.h`、`stm32f4xx.h` 等芯片头文件。

## 1. 复制进 Keil 工程与头文件路径

1. 使用小组已有的 STM32F429 工程模板（先确认它使用 HAL 库还是标准外设库 SPL，**UNCONFIRMED**）。不要新建一套与本仓库无关的时钟/启动文件来覆盖原工程。
2. 把 `firmware/app/` 下 4 个 `.c` 文件和全部 `.h` 文件复制到 Keil 工程源码目录，例如 `<Keil工程目录>/Application/User/FirmwareApp/`（路径只是示例，按实际工程调整）：
   - `mpu6050_app.c`
   - `sensor_service.c`
   - `comm_protocol.c`
   - `app_state_machine.c`
3. 在 Keil 左侧 Project 窗口右键源码分组（如 `Application/User`）→ **Add Existing Files to Group...**，把上述 4 个 `.c` 加进去；`.h` 不必加入分组，但必须能被找到。
4. 打开 **Options for Target（魔术棒）→ C/C++ → Include Paths**，新增存放这些头文件的目录，例如：
   - `Application\User\FirmwareApp`（相对路径写法以 `.uvprojx` 所在目录为基准，按实际放置位置填写）
   - 若源码放在工程目录之外，也可直接添加绝对路径 `D:\...\gesture_recognition\firmware\app`，但交付前建议改为相对路径或统一目录结构。
5. 在 C/C++ 设置中启用 C99（Arm Compiler 5 勾选 **C99 Mode**；Arm Compiler 6 在 Misc Controls 加 `-std=c99` 或选对应 GNU99/C99 语言标准）。`app/*.c` 只依赖 `<stdint.h>`、`<stdbool.h>`、`<stddef.h>`、`<string.h>`、`<stdio.h>` 标准头。
6. **单独新建一个硬件相关的 `bsp_adapter.c`** 放进你自己的 Keil 工程（本目录不提供它，以免把未确认的引脚/库类型写死），在这个文件里包含你的芯片头文件并实现下文 6 个 BSP 函数。
7. 浮点格式化检查：`comm_format_sample` 使用 `snprintf(..., "%.2f", ...)`。若工程启用了 MicroLIB 或精简 printf 导致温度小数输出异常，请改用完整 C 库（关闭 MicroLIB 后确认链接空间足够），或在确认协议后改成定点百分之一度输出；改动前先确认老师协议是否允许。

## 2. 必须实现的 BSP 接口（共 6 个）

以下签名在 `bsp_adapter.h` 声明，业务 `.c` 中的调用与此完全一致。统一返回约定：**`0` 成功，负值失败**（`BSP_ERR_PARAM=-1`、`BSP_ERR_I2C=-2`、`BSP_ERR_TIMEOUT=-3`、`BSP_ERR_BUSY=-4`、`BSP_ERR_UART=-5`、`BSP_ERR_NO_SPACE=-6`，也可返回自定义负错误码）。

```c
int bsp_i2c_write_reg(uint8_t dev_addr, uint8_t reg, uint8_t value);
int bsp_i2c_read_reg(uint8_t dev_addr, uint8_t reg, uint8_t *value);
int bsp_i2c_read_regs(uint8_t dev_addr, uint8_t start_reg, uint8_t *buf, uint16_t len);
int bsp_uart_send(const uint8_t *data, uint16_t len);
uint32_t bsp_millis(void);
void bsp_delay_ms(uint32_t ms);
```

### 2.1 I2C 读写映射与地址约定

- 上层传入 `dev_addr` 一律是 **7 位地址**。MPU6050 `AD0` 接 GND 时为 `0x68`；若接 VCC 则为 `0x69`，需改 `MPU6050_I2C_ADDR_7BIT` 并确认硬件地址。
- **HAL 库**：`HAL_I2C_Mem_Read/Write` 的设备地址参数要求 8 位形式，因此在你的 `bsp_adapter.c` 中传 `(uint8_t)(dev_addr << 1)`（`0x68` 变成写地址 `0xD0`），内存地址长度选 `I2C_MEMADD_SIZE_8BIT`，超时先可设 `100 ms` 并在联调后收敛。返回 `HAL_OK` 才返回 `0`，其余映射为负值。`read_regs` 用一次连续读，不要拆成 14 次单字节读导致采样周期超预算。
- **标准外设库（SPL）**：在 `bsp_adapter.c` 中包含 `stm32f4xx_i2c.h`、`stm32f4xx_gpio.h` 等，手工完成起始条件、7 位地址写/读阶段（SPL 的 `I2C_Send7bitAddress` 的 `direction` 参数与底层 R/W 位对应关系需仔细核对，写阶段发写方向，重复起始后读阶段发读方向）、`EV5/EV6/EV7/EV8/EV8_2` 等事件等待、ACK/NACK 与 `STOP` 生成、错误标志清除与有限超时。超时要返回负值，禁止死等总线。
- 引脚、I2C 实例、上下拉与复用号均未确认，见第 5 节；不要照抄示例就假定使用 `hi2c1` 或 `hi2c2`。

### 2.2 UART 发送、接收与时基

- **`bsp_uart_send` 非阻塞/入队语义（推荐）**：维护 UART 发送环形缓冲与 `HAL_UART_Transmit_IT` 状态。只有整帧 `len` 字节都能放入环形缓冲时才拷贝并入队、启动 IT 并返回 `0`；剩余空间不足时 **整帧不入队** 并返回负值（如 `BSP_ERR_NO_SPACE`）。绝不能先写一半字节再返回失败，否则上层丢帧重试会拼出半行乱码。发送完成回调 `HAL_UART_TxCpltCallback` 中继续搬运后续字节或关闭发送中断。
- 简化验证也可以用阻塞式 `HAL_UART_Transmit(..., timeout_ms)` 或 SPL 轮询 `USART_FLAG_TXE/TC`：等整帧真正发送完成才返回 `0`，超时返回负值。注意 100 Hz 每帧约 40～55 字节，115200 波特率（8N1）下一帧约 3.5～4.8 ms，阻塞发送会挤占主循环预算；921600 则宽裕得多。业务层遇到 UART 发送负值只累加 `uart_drop_count` 丢弃该样本，**不会**误判成 I2C 故障。
- **波特率 UNCONFIRMED**：材料同时出现 `115200` 和 `921600`。串口格式默认建议 8 数据位、无校验、1 停止位（8N1），同样需与课件及上位机 `configs/app_config.json` 的 `serial.baudrate` 对齐。确认后集中修改串口初始化。
- **时基与延时**：HAL 用 `HAL_GetTick()` 实现 `bsp_millis()`，用 `HAL_Delay(ms)` 实现 `bsp_delay_ms(ms)`；SPL 工程需用 SysTick 1 ms 中断维护 `volatile uint32_t` 毫秒计数并实现两个函数。`bsp_delay_ms` 只被 `mpu6050_init` 用来等待唤醒后的 50 ms 稳定时间，主循环采样本身不靠延时推进。
- **UART 接收喂入**：业务层不直接读 UART 寄存器。建议串口接收中断只把字节放进 RX 环形缓冲（或使用 `HAL_UART_Receive_IT` 单字节接收并在回调中重新挂接收），主循环取出每个字节调用 `app_sm_on_rx_byte(&g_app_sm, ch)`。虽然本实现的命令回调只把命令放进小队列、不直接做 I2C/串口发送，但主循环统一消费 RX 环形缓冲更容易避免中断优先级与重入问题。

## 3. 主循环接入与状态机行为

下面是结构示意（变量名与初始化句柄按你的工程调整，**不要照抄未确认的引脚/波特率**）：

```c
#include "app_state_machine.h"
#include "bsp_adapter.h"

static app_sm_t g_app_sm;
static volatile uint32_t g_tick_10ms;

int main(void)
{
    /* 1. 原工程完成 HAL/SPL、时钟、GPIO、I2C、USART 初始化（不在本目录重复实现）。 */
    app_sm_init(&g_app_sm, NULL); /* 使用默认配置；也可先填 app_sm_config_t 再传入 */

    while (1) {
        uint8_t byte;
        uint32_t now = bsp_millis();

        /* 从你的 UART 接收环形缓冲逐个取字节（伪代码，函数需自行实现）： */
        while (uart_rx_ring_pop(&byte)) {
            app_sm_on_rx_byte(&g_app_sm, byte);
        }

        /* 方式一：直接轮询毫秒时基，内部按 10 ms 周期判断到点： */
        app_sm_step(&g_app_sm, now);
        /* 方式二：10 ms 定时标志置位时调用 app_sm_on_tick(&g_app_sm, now)，二者选一种即可。 */
        (void)g_tick_10ms;
    }
}
```

也可直接调用无参时间的 `app_sm_poll(&g_app_sm)`（内部用 `bsp_millis()`）。`app_sm_step / app_sm_on_tick` 不要在 SysTick 中断里调用，因为里面会执行 I2C 读取和 `snprintf`。

状态与默认流程（配置通过 `app_sm_config_t` 修改，默认值来自 `app_sm_config_default`）：

- 上电进入 `APP_STATE_INIT`：执行 WHO_AM_I 检查（期望 `0x68`）、唤醒 `PWR_MGMT_1`、写 `CONFIG`（DLPF 默认 3）、`SMPLRT_DIV`（默认 9，DLPF 开启时输出速率约 1 kHz / (1+9) ≈ 100 Hz）、`GYRO_CONFIG` / `ACCEL_CONFIG`（默认 FS_SEL=0，±250 dps / ±2g），成功后回“初始化完成”并进入 `IDLE`。失败按间隔重试，耗尽后进 `ERROR`。
- **开始命令**：默认 `calibrate_on_start = false`，由 `IDLE` 直接进 `STREAMING` 并回“正在采集”。若把 `calibrate_on_start` 设为 `true`，则走 `IDLE -> CALIBRATING -> STREAMING`，回“校准完成，正在采集”。
- **校准命令**：在 `IDLE` 下收到“校准”进入 `CALIBRATING`，采集默认 100 帧（100 Hz 下约 1 s），静止方差判据通过则保存 6 轴均值并回 `IDLE`（发“校准完成”）；若是在 `STREAMING` 中收到校准命令，则完成后恢复 `STREAMING`。判据不通过则回 `IDLE` 并发“校准失败”，不误报 I2C 故障。
- **原始值与零偏扣除**：默认 `apply_calibrated_bias = false`，即使做过校准，发出的 6 个整数仍是 **原始 LSB**，便于与上位机模型原始尺度保持一致。需要减零偏时可设 `cfg.apply_calibrated_bias = true` 或运行时调用 `app_sm_set_bias_correction(&g_app_sm, true)`。注意直接减静态均值也会把加速度 Z 轴上的静态重力直流分量减掉；若后续算法需要保留重力方向，应改为只扣零偏估计而非全均值，改动须与算法组同步。
- **停止命令**：从采集或校准回到 `IDLE`，发送“结束采集”。
- **I2C 连续失败**：连续失败达到默认 `5` 次（一次成功采样即清零）进入 `ERROR`，停止发送数据帧、取消未完成校准、发“传感器错误”。在 `ERROR` 下默认每隔 `500 ms` 最多尝试 `3` 次重新初始化；成功则回 `IDLE` 并发“传感器已恢复”，耗尽后停留在 `ERROR` 等待。此后重新发“开始”或“校准”命令可手动触发一次立即恢复尝试；在 `ERROR` 发“结束”则回 `IDLE` 停止自动恢复，后续再发“开始”仍会因 `sensor_ready == false` 先重新初始化。
- 行缓冲上限为 `COMM_RX_LINE_MAX`（默认 128，含 NUL），超长行会丢弃到下一个 `\n` 并累加 `overflow_count`，可用 `comm_rx_overflow_count` 查询。命令默认要求以 `\n` 或 `\r\n` 结尾（单独 `\r` 被忽略），未识别完整行只回调 `COMM_COMMAND_UNKNOWN`，状态机忽略它，不自动回显错误以免干扰数据流。

## 4. 串口协议、编码与已知未确认项

当前默认按课件示例生成一行 ASCII 数值 + 中文标签文本（数据行末尾 `\r\n`，上位机按 `\n` 切行后去掉 `\r` 即可兼容 `configs/app_config.json` 的 `"\n"`）：

```text
加速度: <ax> <ay> <az> 陀螺仪 <gx> <gy> <gz> 温度 <xx.xx>\r\n
```

状态/回复行默认是“正在采集”“结束采集”“正在校准”“校准完成”等 UTF-8 文本行。命令默认是“开始”“结束”“校准”。

- **UNCONFIRMED（编码与协议）**：源码中的中文全部用 UTF-8 十六进制转义字节写成（例如 `"\xE5\xBC\x80\xE5\xA7\x8B"`），因此无论 Keil 源文件保存为 GBK 还是 GCC 按 UTF-8 编译，字符串字面量字节都一致。若实物确认串口必须发 **GBK**，不能只改注释或编码名字：要把 `comm_protocol.h` 中每条中文宏替换为对应的 GBK 十六进制字节序列，并与上位机编码配置同步。
- **固定协议警告**：如果老师最终下发了固定协议（例如 `0xAA 0x55` 帧头 + 长度 + 命令字 + payload + CRC16 的二进制帧，或不同中文标签/分隔符），不得擅用当前文本格式去联调，必须集中重写 `comm_protocol.h/.c` 的组帧与解析并同步修改上位机解析器。源码中已用带负责人、输入、输出和验收标准的统一注释标出协议与编码确认项。
- **量程灵敏度 UNCONFIRMED**：默认 `ACCEL_CONFIG=0x00`（±2g，16384 LSB/g）、`GYRO_CONFIG=0x00`（±250 dps，131 LSB/(°/s)），集中由 `mpu6050_app.h` 的 `MPU6050_*_FS_SEL_DEFAULT` 与 `MPU6050_*_SENSITIVITY_DEFAULT` 管理。如果后续把默认量程改为 ±4g / ±500 dps 等，必须同步改灵敏度宏或量程表。
- 传感器读出的原始结构含 6 轴 `int16_t`、`temp_raw` 原始整数与换算后的 `temperature_c`（`raw/340.0 + 36.53`），同时带 `timestamp_ms` 和成功采样序号 `seq`。注意当前对外文本帧只发课件要求的 6 轴和温度，不发序号/时间戳；若后续要加帧序号用于丢包统计，必须同时改上位机解析正则并获协议确认。

## 5. I2C 引脚 / 实例核对（UNCONFIRMED）

不同材料存在冲突，实物接线前必须核对 **开发板原理图 + 任务指导书 + CubeMX `.ioc`**：

| 候选连接 | 引脚 | STM32F429 常见复用实例 | 必须核对的点 |
| --- | --- | --- | --- |
| 方案 1 | PB10 (SCL) / PB11 (SDA) | I2C2（通常 AF4） | 板上排针是否真的把 PB10/PB11 引到了 MPU6050；PB10 是否同时被占用为其他串口/功能；开漏、上拉电阻阻值与上拉电压 |
| 方案 2 | PB6 (SCL) / PB7 (SDA) | I2C1（通常 AF4） | PB6/PB7 是否与板载其他外设冲突；SCL/SDA 是否接反；排针丝印与 MCU 实际管脚是否一致 |

补充检查：

- 确认 CubeMX 中对应 I2C 外设 Mode 已启用、Pinout 与上表一致、GPIO 为 Alternate Function Open-Drain、上拉电阻接 **3.3V 而非 5V**；外接模块自带上拉时确认总电阻不会过小，必要时测量上拉到 VCC 的电阻。
- 确认 MPU6050 模块 `AD0` 电平：`AD0=GND` 对应 7 位地址 `0x68`，`AD0=3.3V` 对应 `0x69`。先用 I2C 扫描或读 `WHO_AM_I`（应读到 `0x68`）确认通信，再看采样数据。
- 不要把 `WHO_AM_I` 读数值与从机地址混为一谈：即便模块地址因 AD0 改为 `0x69`，`WHO_AM_I` 寄存器典型值仍是 `0x68`。

## 6. SWD 下载调试 与 DAP Link 虚拟串口的区别

1. **SWD 下载/在线调试**：使用的是调试探针的 `SWDIO`、`SWCLK`（STM32F429 上通常为 PA13/PA14，另需 `GND`，需要电平参考时接 `VTref`，复位可选 `NRST`）。Keil 里在 **Options for Target → Debug** 选择 DAPLink / CMSIS-DAP / ST-Link 对应驱动，在 **Settings → Flash Download** 勾选烧写算法与 Reset and Run。SWD 传的是调试与烧录协议，**不会**自动把 `printf` 或 `bsp_uart_send` 的数据送到电脑串口助手（除非额外配置 SWO/ITM 跟踪，本项目未依赖 SWO）。
2. **DAPLink 虚拟串口（CDC VCP）**：驱动装好后 Windows 设备管理器会多出一个 USB 串行设备（COM 号），它桥接的是目标 MCU 的 **USART 引脚 TX/RX**，与 SWD 是两条独立通道。它既能用来打开串口助手/pyserial 收发“开始/结束”和数据行，也不承担 Keil Flash 下载功能（下载仍走 CMSIS-DAP/SWD）。
3. **接线必须匹配 UART 外设**：确认 CubeMX 中业务串口用的是哪个 USART（例如 USART1 常见 PA9-TX / PA10-RX，仅为常见例子，**UNCONFIRMED**）。目标板 `USART_TX -> DAPLink/USB-TTL RX`，目标板 `USART_RX <- DAPLink/USB-TTL TX`，两边 `GND` 必须相连。插错到 SWDIO/SWCLK 或接在另一组未使能的 UART 排针上，即使串口号正确也收不到数据。
4. 部分廉价 DAPLink 克隆只有 CMSIS-DAP 没有 CDC 串口，或者板载串口芯片接到另一组默认 UART；以设备管理器枚举结果和板卡原理图/串口桥跳线为准。

## 7. 上电、供电、电平与排针 GPIO 检查清单

通电前逐项打勾，避免烧片或干扰调压：

- [ ] **核对 MPU6050 模块供电方式**：裸片 `VDD` 只能接 **3.3V**（并确认本地 0.1 µF 去耦）；带稳压的 GY-521 类模块若标有 5V/3.3V 兼容，要查模块原理图确认排针 `VCC` 是否进板载稳压器、`3.3V` 脚是不是稳压后输出，不能凭排针名字盲接 5V。IO 高电平按 3.3V 系统核对。
- [ ] **共地（GND）**：STM32 板、MPU6050、USB-TTL / DAPLink 串口桥三者 GND 可靠相连；没有共地时串口和 I2C 波形都没有共同参考。
- [ ] **避免双电源倒灌**：不要同时用外部电源、USB-TTL 的 5V/3.3V 脚、DAPLink 的电源脚给同一电源轨供电。注意很多 DAPLink/ST-Link 的 `VTref / 3.3V` 引脚是 **目标电压检测输入** 而非给目标板供电的输出，必须查探针说明或测电压；只保留一个明确的供电来源，其余电源线断开。
- [ ] **USB-TTL / DAPLink 串口电平**：确认是 **3.3V CMOS TTL** 电平，而不是 RS-232 电平转换后的 ±电压，也不要把 5V TTL 输出直接接 STM32 非 5V 容忍引脚。USB-TTL 跳线若有 5V/3.3V 档位，先断电拨到正确档再用万用表量确认。
- [ ] **排针丝印与实际 GPIO 核对**：对照原理图用万用表通断档检查排针到 MCU 管脚是否连通，确认 I2C SCL/SDA、UART TX/RX 没有接到电源脚、BOOT 脚或冲突外设；上电前量一下 VCC-GND 电阻无短路。
- [ ] **MPU6050 AD0 与中断脚**：AD0 明确接 GND（得 `0x68`）或按设计接 3.3V，不要悬空；本业务代码默认轮询 `ACCEL_XOUT_H` 突发读取、`INT_ENABLE=0`，所以 MPU6050 的 `INT` 脚可不接。
- [ ] **上电后先低速验证**：先在串口助手（波特率按确认结果设 115200 或 921600）发带换行的“开始”命令，确认收到“正在采集”和连续数据行，再发“结束”确认回到“结束采集”。若中文显示乱码但数值行可读，优先检查串口助手编码（UTF-8/GBK）和波特率，不要盲目改字符串。

## 8. 宿主机检查方式（Git Bash / PowerShell）

在仓库根目录 `gesture_recognition/` 下执行（无需芯片头文件，`-fsyntax-only` 不需要链接，故不需要实现 `bsp_adapter`）：

```bash
gcc -std=c99 -Wall -Wextra -Werror -fsyntax-only firmware/app/*.c -Ifirmware/app
```

PowerShell 中命令相同（只要 `gcc` 在 PATH 中）。若要把全部 `.c` 链接成宿主机可执行程序做测试，还需要在测试目录另写一个模拟 BSP（提供 I2C 假寄存器、UART 字符串捕获、`millis` 假时钟），**不要把测试桩放进 Keil 固件分组**。

当前验证记录：上述 GCC `-std=c99 -Wall -Wextra -Werror -fsyntax-only` 命令零错误零警告通过。**Keil 编译、SWD 下载、I2C 引脚与实例、波特率、中文命令/数据编码及实物 100 Hz 连续采集均待实物确认。**
