#ifndef BSP_ADAPTER_H
#define BSP_ADAPTER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BSP_OK 0
#define BSP_ERR_PARAM (-1)
#define BSP_ERR_I2C (-2)
#define BSP_ERR_TIMEOUT (-3)
#define BSP_ERR_BUSY (-4)
#define BSP_ERR_UART (-5)
#define BSP_ERR_NO_SPACE (-6)

/* UNCONFIRMED: 引脚与 I2C 实例可能是 PB10/PB11(I2C2) 或 PB6/PB7(I2C1)。 */
// TODO(CONFIRM/A): 核对原理图、任务指导书与 CubeMX 中的 MPU6050 I2C 引脚和实例 | 输入: 板卡原理图、任务指导书、CubeMX 配置截图 | 输出: bsp_i2c_* 适配实现中的 I2C 句柄与 GPIO 配置 | 验收: 原理图引脚、I2C 外设编号、AF 复用与实测总线扫描一致
// TODO(IMPL/A): 确认工程使用 HAL 库还是标准外设库并实现全部 bsp_adapter 函数 | 输入: Keil 工程现有库文件、stm32f4xx_hal_conf.h 或标准库外设驱动 | 输出: Keil 工程中的 bsp_adapter.c（本目录不生成该硬件相关文件） | 验收: 六个 bsp 函数在 Keil 下链接无未定义符号，I2C 读写与毫秒时基实测正常
/* UNCONFIRMED: 波特率候选为 115200 与 921600。 */
// TODO(CONFIRM/A,C): 确认实物串口波特率并与上位机 serial.baudrate 对齐 | 输入: 课件串口参数、Keil 串口初始化代码、上位机联调结果 | 输出: Keil 串口初始化波特率（115200 或 921600）及上位机配置 | 验收: 开始与停止命令无乱码、100 Hz 连续数据行无明显丢行或帧错误

/*
 * 统一约定：
 * - 返回值 0 表示成功，负值表示错误（可使用上面的 BSP_ERR_*，也可返回更具体的负错误码）。
 * - dev_addr 一律传 7 位 I2C 地址（MPU6050 AD0=0 时为 0x68）。
 *   HAL_I2C_Mem_Read/Write 需要 8 位地址，适配层内使用 (uint8_t)(dev_addr << 1)。
 * - 本头文件只声明接口，不包含任何 STM32 芯片头文件。
 */

/* 向 7 位地址 dev_addr 的寄存器 reg 写 1 字节；非阻塞或阻塞由适配实现决定，返回时须已完成或明确报错。 */
int bsp_i2c_write_reg(uint8_t dev_addr, uint8_t reg, uint8_t value);

/* 从 7 位地址 dev_addr 的寄存器 reg 读 1 字节到 value；value 为空或长度非法返回负值。 */
int bsp_i2c_read_reg(uint8_t dev_addr, uint8_t reg, uint8_t *value);

/* 从 start_reg 连续突发读取 len 字节到 buf；len==0 可直接返回 0。 */
int bsp_i2c_read_regs(uint8_t dev_addr, uint8_t start_reg, uint8_t *buf, uint16_t len);

/*
 * 串口发送 data[0..len-1]，len 单位是字节。
 * 推荐非阻塞/入队语义：数据全部成功放入发送环形缓冲或全部启动 IT/DMA 发送才返回 0；
 * 若剩余缓冲不足，必须整帧不接收并返回负值（如 BSP_ERR_NO_SPACE），不得部分入队后返回负值。
 * 若用阻塞式 HAL_UART_Transmit 实现，也应等整帧发送完返回 0，超时/失败返回负值。
 * 不允许在本函数内静默截断字符串；业务层不会发送内嵌 NUL。
 */
int bsp_uart_send(const uint8_t *data, uint16_t len);

/* 返回上电以来毫秒计数（HAL_GetTick 或 SysTick 毫秒计数，允许 32 位回绕）。 */
uint32_t bsp_millis(void);

/* 毫秒延时；仅用于上电初始化等短等待，主循环业务不得依赖长延时。 */
void bsp_delay_ms(uint32_t ms);

#ifdef __cplusplus
}
#endif

#endif
