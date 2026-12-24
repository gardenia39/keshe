#include "app_state_machine.h"

#include <stddef.h>
#include <string.h>

#include "bsp_adapter.h"
#include "mpu6050_app.h"

#define APP_SM_DEFAULT_MAX_I2C_ERRORS 5u
#define APP_SM_DEFAULT_RECOVERY_ATTEMPTS 3u
#define APP_SM_DEFAULT_RECOVERY_DELAY_MS 500u

static bool app_time_reached(uint32_t now_ms, uint32_t target_ms)
{
    return (int32_t)(now_ms - target_ms) >= 0;
}

static void app_command_cb(comm_command_t command, void *user);

void app_sm_config_default(app_sm_config_t *cfg)
{
    if (cfg == NULL) {
        return;
    }
    cfg->sample_period_ms = SENSOR_SERVICE_DEFAULT_PERIOD_MS;
    cfg->calibration_frames = SENSOR_SERVICE_DEFAULT_CALIB_FRAMES;
    cfg->calibrate_on_start = false;
    cfg->apply_calibrated_bias = false;
    cfg->max_consecutive_i2c_errors = APP_SM_DEFAULT_MAX_I2C_ERRORS;
    cfg->max_recovery_attempts = APP_SM_DEFAULT_RECOVERY_ATTEMPTS;
    cfg->recovery_retry_delay_ms = APP_SM_DEFAULT_RECOVERY_DELAY_MS;
}

void app_sm_init(app_sm_t *sm, const app_sm_config_t *cfg)
{
    uint32_t now;
    if (sm == NULL) {
        return;
    }
    memset(sm, 0, sizeof(*sm));
    if (cfg != NULL) {
        sm->cfg = *cfg;
    } else {
        app_sm_config_default(&sm->cfg);
    }
    if (sm->cfg.sample_period_ms == 0u) {
        sm->cfg.sample_period_ms = SENSOR_SERVICE_DEFAULT_PERIOD_MS;
    }
    if (sm->cfg.calibration_frames < 2u) {
        sm->cfg.calibration_frames = SENSOR_SERVICE_DEFAULT_CALIB_FRAMES;
    }
    if (sm->cfg.max_consecutive_i2c_errors == 0u) {
        sm->cfg.max_consecutive_i2c_errors = APP_SM_DEFAULT_MAX_I2C_ERRORS;
    }
    if (sm->cfg.max_recovery_attempts == 0u) {
        sm->cfg.max_recovery_attempts = APP_SM_DEFAULT_RECOVERY_ATTEMPTS;
    }
    if (sm->cfg.recovery_retry_delay_ms == 0u) {
        sm->cfg.recovery_retry_delay_ms = APP_SM_DEFAULT_RECOVERY_DELAY_MS;
    }

    now = bsp_millis();
    sensor_service_init(&sm->sensor, sm->cfg.sample_period_ms, now);
    sensor_service_set_bias_enabled(&sm->sensor, sm->cfg.apply_calibrated_bias);
    comm_rx_init(&sm->comm, app_command_cb, sm);
    sm->state = APP_STATE_INIT;
    sm->next_recovery_ms = now;
}

static void app_command_cb(comm_command_t command, void *user)
{
    app_sm_t *sm = (app_sm_t *)user;
    uint8_t next_tail;
    if (sm == NULL || command == COMM_COMMAND_NONE || command == COMM_COMMAND_UNKNOWN) {
        return;
    }
    next_tail = (uint8_t)((sm->cmd_tail + 1u) % APP_SM_CMD_QUEUE_SIZE);
    if (next_tail == sm->cmd_head) {
        sm->cmd_drop_count++;
        return;
    }
    sm->cmd_queue[sm->cmd_tail] = command;
    sm->cmd_tail = next_tail;
}

static void app_send_status(const char *text)
{
    (void)comm_send_text(text);
}

static void app_reset_stream_runtime(app_sm_t *sm, uint32_t now_ms)
{
    sm->consecutive_i2c_errors = 0u;
    sm->recovery_attempts = 0u;
    sensor_service_reset_schedule(&sm->sensor, now_ms);
}

static void app_enter_error(app_sm_t *sm, uint32_t now_ms)
{
    sensor_service_cancel_calibration(&sm->sensor);
    sm->state = APP_STATE_ERROR;
    sm->sensor_ready = false;
    sm->calibrate_then_stream = false;
    sm->recovery_attempts = 0u;
    sm->consecutive_i2c_errors = 0u;
    sm->next_recovery_ms = now_ms + sm->cfg.recovery_retry_delay_ms;
    app_send_status(COMM_STATUS_ERROR);
}

static bool app_try_init_now(app_sm_t *sm, uint32_t now_ms)
{
    int rc = mpu6050_init();
    if (rc == BSP_OK) {
        app_reset_stream_runtime(sm, now_ms);
        sm->sensor_ready = true;
        return true;
    }
    return false;
}

static void app_start_stream(app_sm_t *sm, uint32_t now_ms)
{
    app_reset_stream_runtime(sm, now_ms);
    sm->state = APP_STATE_STREAMING;
    app_send_status(COMM_STATUS_STREAMING);
}

static bool app_begin_calibration(app_sm_t *sm, bool then_stream)
{
    int rc = sensor_service_start_calibration(&sm->sensor, sm->cfg.calibration_frames);
    if (rc != 0) {
        return false;
    }
    sm->calibrate_then_stream = then_stream;
    sm->consecutive_i2c_errors = 0u;
    sm->state = APP_STATE_CALIBRATING;
    app_send_status(COMM_STATUS_CALIBRATING);
    return true;
}

static void app_handle_start(app_sm_t *sm, uint32_t now_ms)
{
    if (sm->state == APP_STATE_CALIBRATING || sm->state == APP_STATE_STREAMING) {
        return;
    }
    if (sm->state == APP_STATE_INIT) {
        /* INIT 完成前忽略开始命令；主循环也可在 IDLE 后由上位机重发。 */
        return;
    }
    if (!sm->sensor_ready || sm->state == APP_STATE_ERROR) {
        /* 手动开始命令额外触发一次立即恢复尝试，不受自动恢复次数耗尽限制。 */
        if (!app_try_init_now(sm, now_ms)) {
            sm->next_recovery_ms = now_ms + sm->cfg.recovery_retry_delay_ms;
            return;
        }
    }
    if (sm->cfg.calibrate_on_start) {
        if (app_begin_calibration(sm, true)) {
            return;
        }
    }
    app_start_stream(sm, now_ms);
}

static void app_handle_stop(app_sm_t *sm, uint32_t now_ms)
{
    if (sm->state == APP_STATE_CALIBRATING) {
        sensor_service_cancel_calibration(&sm->sensor);
    }
    if (sm->state != APP_STATE_INIT) {
        app_reset_stream_runtime(sm, now_ms);
        sm->state = APP_STATE_IDLE;
    }
    app_send_status(COMM_STATUS_STOPPED);
}

static void app_handle_calibrate(app_sm_t *sm, uint32_t now_ms)
{
    bool then_stream;
    if (sm->state == APP_STATE_INIT || sm->state == APP_STATE_CALIBRATING) {
        return;
    }
    if (!sm->sensor_ready || sm->state == APP_STATE_ERROR) {
        if (!app_try_init_now(sm, now_ms)) {
            sm->next_recovery_ms = now_ms + sm->cfg.recovery_retry_delay_ms;
            return;
        }
    }
    then_stream = sm->state == APP_STATE_STREAMING;
    if (!app_begin_calibration(sm, then_stream)) {
        sm->state = APP_STATE_IDLE;
        app_send_status(COMM_STATUS_CALIB_FAILED);
    }
}

static void app_process_command(app_sm_t *sm, comm_command_t command, uint32_t now_ms)
{
    switch (command) {
    case COMM_COMMAND_START:
        app_handle_start(sm, now_ms);
        break;
    case COMM_COMMAND_STOP:
        app_handle_stop(sm, now_ms);
        break;
    case COMM_COMMAND_CALIBRATE:
        app_handle_calibrate(sm, now_ms);
        break;
    default:
        break;
    }
}

static void app_note_sample_failure(app_sm_t *sm, uint32_t now_ms)
{
    sm->sample_error_count++;
    sm->consecutive_i2c_errors++;
    if (sm->consecutive_i2c_errors >= sm->cfg.max_consecutive_i2c_errors) {
        app_enter_error(sm, now_ms);
    }
}

static void app_step_sampling(app_sm_t *sm, uint32_t now_ms)
{
    sensor_sample_t sample;
    bool produced = false;
    int rc = sensor_service_poll(&sm->sensor, now_ms, &sample, &produced);
    if (rc != 0) {
        app_note_sample_failure(sm, now_ms);
        return;
    }
    if (!produced) {
        return;
    }

    if (sm->state == APP_STATE_CALIBRATING) {
        int cal_rc = sensor_service_feed_calibration(&sm->sensor, &sample);
        sm->consecutive_i2c_errors = 0u;
        if (cal_rc == 0) {
            return;
        }
        if (cal_rc == SENSOR_SERVICE_CALIB_DONE) {
            app_reset_stream_runtime(sm, now_ms);
            if (sm->calibrate_then_stream) {
                sm->state = APP_STATE_STREAMING;
                app_send_status(COMM_STATUS_CALIB_OK_STREAMING);
            } else {
                sm->state = APP_STATE_IDLE;
                app_send_status(COMM_STATUS_CALIB_DONE);
            }
        } else {
            app_reset_stream_runtime(sm, now_ms);
            sm->state = APP_STATE_IDLE;
            app_send_status(COMM_STATUS_CALIB_FAILED);
        }
        return;
    }

    sm->consecutive_i2c_errors = 0u;
    if (sm->state == APP_STATE_STREAMING) {
        int16_t axes[6];
        char line[COMM_SAMPLE_LINE_MAX];
        int len;
        sensor_service_get_axes(&sm->sensor, &sample, axes);
        len = comm_format_sample(line, sizeof(line),
                                 axes[0], axes[1], axes[2],
                                 axes[3], axes[4], axes[5],
                                 sample.temperature_c);
        if (len > 0) {
            if (bsp_uart_send((const uint8_t *)line, (uint16_t)len) != BSP_OK) {
                /* UART 发送缓冲满属于可丢弃样本，不计入 I2C 失败。 */
                sm->uart_drop_count++;
            }
        }
    }
}

static void app_step_recovery_timer(app_sm_t *sm, uint32_t now_ms)
{
    if (!app_time_reached(now_ms, sm->next_recovery_ms)) {
        return;
    }
    if (sm->recovery_attempts < sm->cfg.max_recovery_attempts) {
        sm->recovery_attempts++;
        if (app_try_init_now(sm, now_ms)) {
            sm->state = APP_STATE_IDLE;
            app_send_status(COMM_STATUS_RECOVERED);
            return;
        }
    }
    sm->next_recovery_ms = now_ms + sm->cfg.recovery_retry_delay_ms;
}

void app_sm_step(app_sm_t *sm, uint32_t now_ms)
{
    uint8_t processed = 0u;
    if (sm == NULL) {
        return;
    }

    /* 每次循环最多消费固定数量命令，避免异常命令流饿死采样。 */
    while (sm->cmd_head != sm->cmd_tail && processed < (APP_SM_CMD_QUEUE_SIZE - 1u)) {
        comm_command_t command = sm->cmd_queue[sm->cmd_head];
        sm->cmd_head = (uint8_t)((sm->cmd_head + 1u) % APP_SM_CMD_QUEUE_SIZE);
        app_process_command(sm, command, now_ms);
        processed++;
    }

    switch (sm->state) {
    case APP_STATE_INIT:
        if (app_time_reached(now_ms, sm->next_recovery_ms)) {
            sm->recovery_attempts++;
            if (app_try_init_now(sm, now_ms)) {
                sm->state = APP_STATE_IDLE;
                app_send_status(COMM_STATUS_INIT_OK);
            } else if (sm->recovery_attempts >= sm->cfg.max_recovery_attempts) {
                app_enter_error(sm, now_ms);
            } else {
                sm->next_recovery_ms = now_ms + sm->cfg.recovery_retry_delay_ms;
            }
        }
        break;

    case APP_STATE_CALIBRATING:
    case APP_STATE_STREAMING:
        app_step_sampling(sm, now_ms);
        break;

    case APP_STATE_ERROR:
        app_step_recovery_timer(sm, now_ms);
        break;

    case APP_STATE_IDLE:
    default:
        break;
    }
}

void app_sm_poll(app_sm_t *sm)
{
    app_sm_step(sm, bsp_millis());
}

void app_sm_on_tick(app_sm_t *sm, uint32_t now_ms)
{
    app_sm_step(sm, now_ms);
}

void app_sm_on_rx_byte(app_sm_t *sm, uint8_t byte)
{
    if (sm != NULL) {
        /* 回调只入队命令索引，不在串口接收上下文中执行 I2C 或 UART 发送。 */
        (void)comm_rx_feed_byte(&sm->comm, byte);
    }
}

void app_sm_post_event(app_sm_t *sm, app_event_t event, uint32_t now_ms)
{
    if (sm == NULL) {
        return;
    }
    switch (event) {
    case APP_EVENT_INIT_COMPLETE:
        if (sm->state == APP_STATE_INIT) {
            app_reset_stream_runtime(sm, now_ms);
            sm->state = APP_STATE_IDLE;
            app_send_status(COMM_STATUS_INIT_OK);
        }
        break;
    case APP_EVENT_START_COMMAND:
        app_handle_start(sm, now_ms);
        break;
    case APP_EVENT_STOP_COMMAND:
        app_handle_stop(sm, now_ms);
        break;
    case APP_EVENT_CALIBRATE_COMMAND:
        app_handle_calibrate(sm, now_ms);
        break;
    case APP_EVENT_TICK:
        app_sm_step(sm, now_ms);
        break;
    case APP_EVENT_SAMPLE_I2C_FAILURE:
        app_note_sample_failure(sm, now_ms);
        break;
    case APP_EVENT_UART_BYTE:
        /* 字节值通过 app_sm_on_rx_byte(sm, byte) 传入，本事件不携带字节参数。 */
        break;
    default:
        break;
    }
}

void app_sm_set_bias_correction(app_sm_t *sm, bool enabled)
{
    if (sm != NULL) {
        sm->cfg.apply_calibrated_bias = enabled;
        sensor_service_set_bias_enabled(&sm->sensor, enabled);
    }
}

app_state_t app_sm_state(const app_sm_t *sm)
{
    return sm == NULL ? APP_STATE_ERROR : sm->state;
}
