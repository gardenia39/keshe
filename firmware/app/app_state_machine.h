#ifndef APP_STATE_MACHINE_H
#define APP_STATE_MACHINE_H

#include <stdbool.h>
#include <stdint.h>

#include "comm_protocol.h"
#include "sensor_service.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    APP_STATE_INIT = 0,
    APP_STATE_IDLE,
    APP_STATE_CALIBRATING,
    APP_STATE_STREAMING,
    APP_STATE_ERROR
} app_state_t;

typedef enum {
    APP_EVENT_INIT_COMPLETE = 0,
    APP_EVENT_START_COMMAND,
    APP_EVENT_STOP_COMMAND,
    APP_EVENT_CALIBRATE_COMMAND,
    APP_EVENT_TICK,
    APP_EVENT_SAMPLE_I2C_FAILURE,
    APP_EVENT_UART_BYTE
} app_event_t;

typedef struct {
    uint32_t sample_period_ms;
    uint16_t calibration_frames;
    /* false 时开始命令直接进入 STREAMING；true 时开始命令先走 CALIBRATING。 */
    bool calibrate_on_start;
    /* 默认 false：发送原始 LSB；true 时标定成功后的数据减去 6 轴零偏均值。 */
    bool apply_calibrated_bias;
    uint8_t max_consecutive_i2c_errors;
    uint8_t max_recovery_attempts;
    uint32_t recovery_retry_delay_ms;
} app_sm_config_t;

#define APP_SM_CMD_QUEUE_SIZE 8u

typedef struct {
    app_state_t state;
    app_sm_config_t cfg;
    sensor_service_t sensor;
    comm_rx_t comm;

    comm_command_t cmd_queue[APP_SM_CMD_QUEUE_SIZE];
    volatile uint8_t cmd_head;
    volatile uint8_t cmd_tail;
    uint32_t cmd_drop_count;

    uint8_t consecutive_i2c_errors;
    uint8_t recovery_attempts;
    bool sensor_ready;
    bool calibrate_then_stream;
    uint32_t next_recovery_ms;
    uint32_t sample_error_count;
    uint32_t uart_drop_count;
} app_sm_t;

void app_sm_config_default(app_sm_config_t *cfg);
void app_sm_init(app_sm_t *sm, const app_sm_config_t *cfg);

/* 非阻塞主循环入口；除 mpu6050_init 内部毫秒唤醒延时外不等待 I2C/UART 完成。 */
void app_sm_step(app_sm_t *sm, uint32_t now_ms);
void app_sm_poll(app_sm_t *sm);
void app_sm_on_tick(app_sm_t *sm, uint32_t now_ms);
void app_sm_on_rx_byte(app_sm_t *sm, uint8_t byte);
void app_sm_post_event(app_sm_t *sm, app_event_t event, uint32_t now_ms);
void app_sm_set_bias_correction(app_sm_t *sm, bool enabled);
app_state_t app_sm_state(const app_sm_t *sm);

#ifdef __cplusplus
}
#endif

#endif
