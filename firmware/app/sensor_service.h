#ifndef SENSOR_SERVICE_H
#define SENSOR_SERVICE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SENSOR_SERVICE_DEFAULT_PERIOD_MS 10u
#define SENSOR_SERVICE_DEFAULT_RATE_HZ 100u

#define SENSOR_SERVICE_ERR_PARAM (-30)
#define SENSOR_SERVICE_ERR_CALIB_UNSTABLE (-31)
#define SENSOR_SERVICE_CALIB_DONE 1

#define SENSOR_SERVICE_DEFAULT_CALIB_FRAMES 100u

/* 标定判据默认值（UNCONFIRMED）：100 帧内 6 轴总体方差上限，单位 LSB^2。 */
#define SENSOR_SERVICE_CAL_MAX_VAR_ACCEL 2500.0
#define SENSOR_SERVICE_CAL_MAX_VAR_GYRO 400.0

typedef struct {
    int16_t ax;
    int16_t ay;
    int16_t az;
    int16_t gx;
    int16_t gy;
    int16_t gz;
    int16_t temp_raw;
    float temperature_c;
    uint32_t timestamp_ms;
    uint32_t seq;
} sensor_sample_t;

typedef struct {
    uint32_t period_ms;
    uint32_t next_due_ms;
    uint32_t seq;

    bool calibrating;
    uint16_t target_frames;
    uint16_t collected_frames;
    int64_t sums[6];
    int64_t sums_sq[6];

    int32_t bias[6];
    bool bias_valid;
    /* 默认 false：对外输出原始 LSB；true 且 bias_valid 时才减去零偏均值。 */
    bool bias_enabled;
} sensor_service_t;

void sensor_service_init(sensor_service_t *svc, uint32_t period_ms, uint32_t now_ms);
void sensor_service_reset_schedule(sensor_service_t *svc, uint32_t now_ms);

/* 到点则非阻塞读取一帧并置 *produced=true；未到点置 false 并返回 0；I2C 失败原样返回负值。 */
int sensor_service_poll(sensor_service_t *svc, uint32_t now_ms, sensor_sample_t *out, bool *produced);

int sensor_service_start_calibration(sensor_service_t *svc, uint16_t target_frames);
void sensor_service_cancel_calibration(sensor_service_t *svc);
bool sensor_service_calibration_active(const sensor_service_t *svc);

/* 返回 0=继续采集；SENSOR_SERVICE_CALIB_DONE=完成且判据通过；SENSOR_SERVICE_ERR_CALIB_UNSTABLE=完成但未收敛。 */
int sensor_service_feed_calibration(sensor_service_t *svc, const sensor_sample_t *sample);

void sensor_service_set_bias_enabled(sensor_service_t *svc, bool enabled);
bool sensor_service_bias_enabled(const sensor_service_t *svc);
bool sensor_service_bias_valid(const sensor_service_t *svc);
void sensor_service_clear_bias(sensor_service_t *svc);

/* 输出 6 轴 int16；仅在 bias_enabled 且 bias_valid 时减去标定均值。 */
void sensor_service_get_axes(const sensor_service_t *svc, const sensor_sample_t *sample, int16_t axes_out[6]);

float sensor_service_temperature_c(int16_t temp_raw);

#ifdef __cplusplus
}
#endif

#endif
