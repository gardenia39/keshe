#ifndef MPU6050_APP_H
#define MPU6050_APP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MPU6050_I2C_ADDR_7BIT 0x68u
/* 若某适配层直接调用要求 8 位写地址的接口，使用 (MPU6050_I2C_ADDR_7BIT << 1)，即 0xD0。 */
#define MPU6050_I2C_ADDR_WRITE_8BIT ((uint8_t)(MPU6050_I2C_ADDR_7BIT << 1))
#define MPU6050_I2C_ADDR_READ_8BIT ((uint8_t)((MPU6050_I2C_ADDR_7BIT << 1) | 1u))

#define MPU6050_REG_SMPLRT_DIV 0x19u
#define MPU6050_REG_CONFIG 0x1Au
#define MPU6050_REG_GYRO_CONFIG 0x1Bu
#define MPU6050_REG_ACCEL_CONFIG 0x1Cu
#define MPU6050_REG_INT_ENABLE 0x38u
#define MPU6050_REG_ACCEL_XOUT_H 0x3Bu
#define MPU6050_REG_TEMP_OUT_H 0x41u
#define MPU6050_REG_GYRO_XOUT_H 0x43u
#define MPU6050_REG_PWR_MGMT_1 0x6Bu
#define MPU6050_REG_WHO_AM_I 0x75u
#define MPU6050_WHO_AM_I_EXPECTED 0x68u

#define MPU6050_ERR_PARAM (-10)
#define MPU6050_ERR_WHO_AM_I (-11)

/* 默认 FS_SEL=0：加速度 ±2g、陀螺仪 ±250 dps（手册标称灵敏度，UNCONFIRMED：尚未实物标定）。 */
// TODO(CONFIRM/A): 确认加速度与陀螺仪量程配置值及对应灵敏度系数 | 输入: 实物量程需求、MPU6050 数据手册灵敏度表、mpu6050_set_ranges 实配值 | 输出: MPU6050_*_FS_SEL_DEFAULT 与 MPU6050_*_SENSITIVITY_DEFAULT 宏 | 验收: 静态放置时加速度模长按所选 LSB/g 换算约为 1g，已知转速下陀螺仪换算无倍率错误
#define MPU6050_ACCEL_FS_SEL_DEFAULT 0x00u
#define MPU6050_GYRO_FS_SEL_DEFAULT 0x00u
#define MPU6050_ACCEL_CONFIG_DEFAULT ((uint8_t)(MPU6050_ACCEL_FS_SEL_DEFAULT << 3))
#define MPU6050_GYRO_CONFIG_DEFAULT ((uint8_t)(MPU6050_GYRO_FS_SEL_DEFAULT << 3))
#define MPU6050_ACCEL_SENSITIVITY_DEFAULT 16384.0f
#define MPU6050_GYRO_SENSITIVITY_DEFAULT 131.0f

/* DLPF_CFG=3 时输出速率约 1 kHz，SMPLRT_DIV=9 对应约 100 Hz。 */
#define MPU6050_DLPF_CFG_DEFAULT 0x03u
#define MPU6050_SMPLRT_DIV_DEFAULT 0x09u
#define MPU6050_PWR_MGMT_1_WAKE 0x00u
#define MPU6050_INT_ENABLE_DEFAULT 0x00u
#define MPU6050_WAKE_DELAY_MS 50u

typedef struct {
    int16_t ax;
    int16_t ay;
    int16_t az;
    int16_t temp_raw;
    int16_t gx;
    int16_t gy;
    int16_t gz;
} mpu6050_raw_t;

int mpu6050_init(void);
int mpu6050_check_who_am_i(void);
int mpu6050_set_ranges(uint8_t accel_fs_sel, uint8_t gyro_fs_sel);
int mpu6050_read_raw(mpu6050_raw_t *raw);
float mpu6050_accel_sensitivity_lsb_per_g(void);
float mpu6050_gyro_sensitivity_lsb_per_dps(void);

#ifdef __cplusplus
}
#endif

#endif
