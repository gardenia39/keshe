#include "mpu6050_app.h"

#include "bsp_adapter.h"

static int16_t mpu6050_be16(const uint8_t *p)
{
    uint16_t u = (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
    if (u <= 0x7FFFu) {
        return (int16_t)u;
    }
    return (int16_t)((int32_t)u - 65536L);
}

int mpu6050_check_who_am_i(void)
{
    uint8_t who = 0u;
    int rc = bsp_i2c_read_reg(MPU6050_I2C_ADDR_7BIT, MPU6050_REG_WHO_AM_I, &who);
    if (rc != BSP_OK) {
        return rc;
    }
    if (who != MPU6050_WHO_AM_I_EXPECTED) {
        return MPU6050_ERR_WHO_AM_I;
    }
    return BSP_OK;
}

int mpu6050_set_ranges(uint8_t accel_fs_sel, uint8_t gyro_fs_sel)
{
    int rc;
    if (accel_fs_sel > 3u || gyro_fs_sel > 3u) {
        return MPU6050_ERR_PARAM;
    }
    rc = bsp_i2c_write_reg(MPU6050_I2C_ADDR_7BIT, MPU6050_REG_ACCEL_CONFIG,
                           (uint8_t)(accel_fs_sel << 3));
    if (rc != BSP_OK) {
        return rc;
    }
    return bsp_i2c_write_reg(MPU6050_I2C_ADDR_7BIT, MPU6050_REG_GYRO_CONFIG,
                             (uint8_t)(gyro_fs_sel << 3));
}

int mpu6050_init(void)
{
    int rc = mpu6050_check_who_am_i();
    if (rc != BSP_OK) {
        return rc;
    }

    rc = bsp_i2c_write_reg(MPU6050_I2C_ADDR_7BIT, MPU6050_REG_PWR_MGMT_1, MPU6050_PWR_MGMT_1_WAKE);
    if (rc != BSP_OK) {
        return rc;
    }
    bsp_delay_ms(MPU6050_WAKE_DELAY_MS);

    rc = bsp_i2c_write_reg(MPU6050_I2C_ADDR_7BIT, MPU6050_REG_CONFIG, MPU6050_DLPF_CFG_DEFAULT);
    if (rc != BSP_OK) {
        return rc;
    }
    rc = bsp_i2c_write_reg(MPU6050_I2C_ADDR_7BIT, MPU6050_REG_SMPLRT_DIV, MPU6050_SMPLRT_DIV_DEFAULT);
    if (rc != BSP_OK) {
        return rc;
    }
    rc = mpu6050_set_ranges(MPU6050_ACCEL_FS_SEL_DEFAULT, MPU6050_GYRO_FS_SEL_DEFAULT);
    if (rc != BSP_OK) {
        return rc;
    }
    return bsp_i2c_write_reg(MPU6050_I2C_ADDR_7BIT, MPU6050_REG_INT_ENABLE, MPU6050_INT_ENABLE_DEFAULT);
}

int mpu6050_read_raw(mpu6050_raw_t *raw)
{
    uint8_t buf[14];
    int rc;
    if (raw == 0) {
        return MPU6050_ERR_PARAM;
    }

    rc = bsp_i2c_read_regs(MPU6050_I2C_ADDR_7BIT, MPU6050_REG_ACCEL_XOUT_H, buf, (uint16_t)sizeof(buf));
    if (rc != BSP_OK) {
        return rc;
    }

    /* 14 字节是 7 个大端 int16：六轴 6 个值加 1 个温度原始值（ax, ay, az, temp, gx, gy, gz）。 */
    raw->ax = mpu6050_be16(&buf[0]);
    raw->ay = mpu6050_be16(&buf[2]);
    raw->az = mpu6050_be16(&buf[4]);
    raw->temp_raw = mpu6050_be16(&buf[6]);
    raw->gx = mpu6050_be16(&buf[8]);
    raw->gy = mpu6050_be16(&buf[10]);
    raw->gz = mpu6050_be16(&buf[12]);
    return BSP_OK;
}

float mpu6050_accel_sensitivity_lsb_per_g(void)
{
    return MPU6050_ACCEL_SENSITIVITY_DEFAULT;
}

float mpu6050_gyro_sensitivity_lsb_per_dps(void)
{
    return MPU6050_GYRO_SENSITIVITY_DEFAULT;
}
