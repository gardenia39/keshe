#include "sensor_service.h"

#include <stddef.h>

#include "mpu6050_app.h"

static bool sensor_time_reached(uint32_t now_ms, uint32_t target_ms)
{
    return (int32_t)(now_ms - target_ms) >= 0;
}

static void sensor_store_bias_mean(sensor_service_t *svc, unsigned index, double mean)
{
    double rounded = mean >= 0.0 ? mean + 0.5 : mean - 0.5;
    svc->bias[index] = (int32_t)rounded;
}

void sensor_service_init(sensor_service_t *svc, uint32_t period_ms, uint32_t now_ms)
{
    unsigned i;
    if (svc == NULL) {
        return;
    }
    svc->period_ms = period_ms == 0u ? SENSOR_SERVICE_DEFAULT_PERIOD_MS : period_ms;
    svc->next_due_ms = now_ms;
    svc->seq = 0u;
    svc->calibrating = false;
    svc->target_frames = 0u;
    svc->collected_frames = 0u;
    svc->bias_valid = false;
    /* 默认发原始 LSB，避免静态重力分量被一并减去；需要扣零偏时显式打开 bias_enabled。 */
    svc->bias_enabled = false;
    for (i = 0u; i < 6u; ++i) {
        svc->sums[i] = 0;
        svc->sums_sq[i] = 0;
        svc->bias[i] = 0;
    }
}

void sensor_service_reset_schedule(sensor_service_t *svc, uint32_t now_ms)
{
    if (svc != NULL) {
        svc->next_due_ms = now_ms;
    }
}

float sensor_service_temperature_c(int16_t temp_raw)
{
    return (float)((double)temp_raw / 340.0 + 36.53);
}

int sensor_service_poll(sensor_service_t *svc, uint32_t now_ms, sensor_sample_t *out, bool *produced)
{
    mpu6050_raw_t raw;
    int rc;
    if (svc == NULL || out == NULL || produced == NULL) {
        return SENSOR_SERVICE_ERR_PARAM;
    }

    *produced = false;
    if (!sensor_time_reached(now_ms, svc->next_due_ms)) {
        return 0;
    }

    rc = mpu6050_read_raw(&raw);
    /* 失败也推进下一个采样点，避免主循环围绕失败时刻密集重试 I2C。 */
    svc->next_due_ms = now_ms + svc->period_ms;
    if (rc != 0) {
        return rc;
    }

    out->ax = raw.ax;
    out->ay = raw.ay;
    out->az = raw.az;
    out->gx = raw.gx;
    out->gy = raw.gy;
    out->gz = raw.gz;
    out->temp_raw = raw.temp_raw;
    out->temperature_c = sensor_service_temperature_c(raw.temp_raw);
    out->timestamp_ms = now_ms;
    svc->seq++;
    out->seq = svc->seq;
    *produced = true;
    return 0;
}

int sensor_service_start_calibration(sensor_service_t *svc, uint16_t target_frames)
{
    unsigned i;
    if (svc == NULL || target_frames < 2u) {
        return SENSOR_SERVICE_ERR_PARAM;
    }
    svc->calibrating = true;
    svc->target_frames = target_frames;
    svc->collected_frames = 0u;
    svc->bias_valid = false;
    for (i = 0u; i < 6u; ++i) {
        svc->sums[i] = 0;
        svc->sums_sq[i] = 0;
        svc->bias[i] = 0;
    }
    return 0;
}

void sensor_service_cancel_calibration(sensor_service_t *svc)
{
    if (svc != NULL) {
        svc->calibrating = false;
        svc->collected_frames = 0u;
        svc->target_frames = 0u;
    }
}

bool sensor_service_calibration_active(const sensor_service_t *svc)
{
    return svc != NULL && svc->calibrating;
}

int sensor_service_feed_calibration(sensor_service_t *svc, const sensor_sample_t *sample)
{
    int32_t values[6];
    unsigned i;
    uint16_t n_frames;
    double variance[6];
    bool stable = true;

    if (svc == NULL || sample == NULL) {
        return SENSOR_SERVICE_ERR_PARAM;
    }
    if (!svc->calibrating) {
        return SENSOR_SERVICE_ERR_PARAM;
    }

    values[0] = sample->ax;
    values[1] = sample->ay;
    values[2] = sample->az;
    values[3] = sample->gx;
    values[4] = sample->gy;
    values[5] = sample->gz;
    for (i = 0u; i < 6u; ++i) {
        svc->sums[i] += (int64_t)values[i];
        svc->sums_sq[i] += (int64_t)values[i] * (int64_t)values[i];
    }
    svc->collected_frames++;

    if (svc->collected_frames < svc->target_frames) {
        return 0;
    }

    // TODO(TUNE/A): 调整静止零偏收敛的方差或极差判据与目标帧数 | 输入: 实物静止时 100 Hz 下至少 30 s 的六轴原始数据 | 输出: SENSOR_SERVICE_CAL_MAX_VAR_ACCEL、SENSOR_SERVICE_CAL_MAX_VAR_GYRO 及 sensor_service_feed_calibration 判据 | 验收: 正常静止放置收敛率满足要求，轻触桌面或手扶模块时不误判为零偏稳定
    for (i = 0u; i < 6u; ++i) {
        double n = (double)svc->collected_frames;
        double mean = (double)svc->sums[i] / n;
        variance[i] = (double)svc->sums_sq[i] / n - mean * mean;
        if (i < 3u) {
            if (variance[i] > SENSOR_SERVICE_CAL_MAX_VAR_ACCEL) {
                stable = false;
            }
        } else if (variance[i] > SENSOR_SERVICE_CAL_MAX_VAR_GYRO) {
            stable = false;
        }
    }

    n_frames = svc->collected_frames;
    svc->calibrating = false;
    svc->target_frames = 0u;
    svc->collected_frames = 0u;
    if (!stable) {
        return SENSOR_SERVICE_ERR_CALIB_UNSTABLE;
    }

    for (i = 0u; i < 6u; ++i) {
        sensor_store_bias_mean(svc, i, (double)svc->sums[i] / (double)n_frames);
    }
    svc->bias_valid = true;
    return SENSOR_SERVICE_CALIB_DONE;
}

void sensor_service_set_bias_enabled(sensor_service_t *svc, bool enabled)
{
    if (svc != NULL) {
        svc->bias_enabled = enabled;
    }
}

bool sensor_service_bias_enabled(const sensor_service_t *svc)
{
    return svc != NULL && svc->bias_enabled;
}

bool sensor_service_bias_valid(const sensor_service_t *svc)
{
    return svc != NULL && svc->bias_valid;
}

void sensor_service_clear_bias(sensor_service_t *svc)
{
    unsigned i;
    if (svc != NULL) {
        svc->bias_valid = false;
        for (i = 0u; i < 6u; ++i) {
            svc->bias[i] = 0;
        }
    }
}

void sensor_service_get_axes(const sensor_service_t *svc, const sensor_sample_t *sample, int16_t axes_out[6])
{
    int32_t v[6];
    unsigned i;
    if (svc == NULL || sample == NULL || axes_out == NULL) {
        return;
    }
    v[0] = sample->ax;
    v[1] = sample->ay;
    v[2] = sample->az;
    v[3] = sample->gx;
    v[4] = sample->gy;
    v[5] = sample->gz;

    for (i = 0u; i < 6u; ++i) {
        int32_t out = v[i];
        if (svc->bias_enabled && svc->bias_valid) {
            out -= svc->bias[i];
        }
        if (out > 32767L) {
            out = 32767L;
        } else if (out < -32768L) {
            out = -32768L;
        }
        axes_out[i] = (int16_t)out;
    }
}
