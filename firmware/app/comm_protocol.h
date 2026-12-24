#ifndef COMM_PROTOCOL_H
#define COMM_PROTOCOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* UNCONFIRMED: 默认按课件中文文本协议，UTF-8 编码；若老师给定固定二进制/CRC 协议不得擅改。 */
// TODO(CONFIRM/A,C): 确认串口命令文本、数据行格式、状态回复、行尾与 UTF-8/GBK 编码 | 输入: 老师正式协议说明或固定协议文件、上位机 protocol_parser.py 与 app_config.json | 输出: COMM_CMD_*、COMM_SAMPLE_FORMAT、COMM_STATUS_* 与行尾/编码设置 | 验收: 固件与上位机连续双向收发测试通过，已知命令、中文标签、负数和温度解析无歧义
/*
 * 中文一律写成 UTF-8 十六进制字节转义，避免 Keil(GBK) 与 GCC(UTF-8) 源文件编码差异。
 * 切到 GBK 时不能只改编码名：必须把每个中文字符替换为对应 GBK 十六进制字节序列。
 * 命令以换行结束（接受 \n 或 \r\n）；若只发命令字节不带换行，不会触发解析回调。
 */
#define COMM_CMD_START_TEXT "\xE5\xBC\x80\xE5\xA7\x8B"
#define COMM_CMD_STOP_TEXT "\xE7\xBB\x93\xE6\x9D\x9F"
#define COMM_CMD_CALIBRATE_TEXT "\xE6\xA0\xA1\xE5\x87\x86"

#define COMM_CMD_START COMM_CMD_START_TEXT
#define COMM_CMD_STOP COMM_CMD_STOP_TEXT
#define COMM_CMD_CALIBRATE COMM_CMD_CALIBRATE_TEXT

#define COMM_LINE_END "\r\n"
#define COMM_SAMPLE_FORMAT "\xE5\x8A\xA0\xE9\x80\x9F\xE5\xBA\xA6: %d %d %d " \
                           "\xE9\x99\x80\xE8\x9E\xBA\xE4\xBB\xAA %d %d %d " \
                           "\xE6\xB8\xA9\xE5\xBA\xA6 %.2f\r\n"

#define COMM_STATUS_STREAMING "\xE6\xAD\xA3\xE5\x9C\xA8\xE9\x87\x87\xE9\x9B\x86\r\n"
#define COMM_STATUS_STOPPED "\xE7\xBB\x93\xE6\x9D\x9F\xE9\x87\x87\xE9\x9B\x86\r\n"
#define COMM_STATUS_CALIBRATING "\xE6\xAD\xA3\xE5\x9C\xA8\xE6\xA0\xA1\xE5\x87\x86\r\n"
#define COMM_STATUS_CALIB_DONE "\xE6\xA0\xA1\xE5\x87\x86\xE5\xAE\x8C\xE6\x88\x90\r\n"
#define COMM_STATUS_CALIB_OK_STREAMING "\xE6\xA0\xA1\xE5\x87\x86\xE5\xAE\x8C\xE6\x88\x90" \
                                       "\xEF\xBC\x8C\xE6\xAD\xA3\xE5\x9C\xA8\xE9\x87\x87\xE9\x9B\x86\r\n"
#define COMM_STATUS_CALIB_FAILED "\xE6\xA0\xA1\xE5\x87\x86\xE5\xA4\xB1\xE8\xB4\xA5\r\n"
#define COMM_STATUS_INIT_OK "\xE5\x88\x9D\xE5\xA7\x8B\xE5\x8C\x96\xE5\xAE\x8C\xE6\x88\x90\r\n"
#define COMM_STATUS_ERROR "\xE4\xBC\xA0\xE6\x84\x9F\xE5\x99\xA8\xE9\x94\x99\xE8\xAF\xAF\r\n"
#define COMM_STATUS_RECOVERED "\xE4\xBC\xA0\xE6\x84\x9F\xE5\x99\xA8\xE5\xB7\xB2\xE6\x81\xA2\xE5\xA4\x8D\r\n"

/* 含结尾 NUL 的行缓冲容量；最大有效命令长度因此为 COMM_RX_LINE_MAX-1。 */
#define COMM_RX_LINE_MAX 128u
#define COMM_SAMPLE_LINE_MAX 96u

#define COMM_ERR_PARAM (-40)
#define COMM_ERR_FORMAT (-41)
#define COMM_ERR_LINE_TOO_LONG (-42)

typedef enum {
    COMM_COMMAND_NONE = 0,
    COMM_COMMAND_START,
    COMM_COMMAND_STOP,
    COMM_COMMAND_CALIBRATE,
    COMM_COMMAND_UNKNOWN
} comm_command_t;

typedef void (*comm_command_cb_t)(comm_command_t command, void *user);

typedef struct {
    uint8_t line[COMM_RX_LINE_MAX];
    size_t length;
    bool discarding;
    uint32_t overflow_count;
    comm_command_cb_t callback;
    void *user;
} comm_rx_t;

void comm_rx_init(comm_rx_t *rx, comm_command_cb_t callback, void *user);
void comm_rx_reset(comm_rx_t *rx);
uint32_t comm_rx_overflow_count(const comm_rx_t *rx);

/* 逐字节喂入；0=普通字节或空行，1=已回调一条完整行，负值=参数错误或超长丢弃。 */
int comm_rx_feed_byte(comm_rx_t *rx, uint8_t byte);

/* 成功返回写入字节数（不含 NUL），失败返回负值；out 不会被截断后当作成功。 */
int comm_format_sample(char *out, size_t out_size,
                       int16_t ax, int16_t ay, int16_t az,
                       int16_t gx, int16_t gy, int16_t gz,
                       float temperature_c);

/* 通过 bsp_uart_send 发送完整 NUL 结尾文本，返回 bsp_uart_send 的结果。 */
int comm_send_text(const char *text);

#ifdef __cplusplus
}
#endif

#endif
