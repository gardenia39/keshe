#include "comm_protocol.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "bsp_adapter.h"

static bool comm_line_equals(const uint8_t *line, size_t length, const char *expected)
{
    size_t expected_len = strlen(expected);
    return length == expected_len && memcmp(line, expected, length) == 0;
}

void comm_rx_init(comm_rx_t *rx, comm_command_cb_t callback, void *user)
{
    if (rx == NULL) {
        return;
    }
    rx->length = 0u;
    rx->discarding = false;
    rx->overflow_count = 0u;
    rx->callback = callback;
    rx->user = user;
    rx->line[0] = 0u;
}

void comm_rx_reset(comm_rx_t *rx)
{
    if (rx != NULL) {
        rx->length = 0u;
        rx->discarding = false;
    }
}

uint32_t comm_rx_overflow_count(const comm_rx_t *rx)
{
    return rx == NULL ? 0u : rx->overflow_count;
}

int comm_rx_feed_byte(comm_rx_t *rx, uint8_t byte)
{
    comm_command_t command = COMM_COMMAND_UNKNOWN;

    if (rx == NULL) {
        return COMM_ERR_PARAM;
    }

    if (byte == (uint8_t)'\r') {
        return 0;
    }

    if (byte == (uint8_t)'\n') {
        if (rx->discarding) {
            rx->discarding = false;
            rx->length = 0u;
            return 0;
        }
        if (rx->length == 0u) {
            return 0;
        }
        rx->line[rx->length] = 0u;
        if (comm_line_equals(rx->line, rx->length, COMM_CMD_START_TEXT)) {
            command = COMM_COMMAND_START;
        } else if (comm_line_equals(rx->line, rx->length, COMM_CMD_STOP_TEXT)) {
            command = COMM_COMMAND_STOP;
        } else if (comm_line_equals(rx->line, rx->length, COMM_CMD_CALIBRATE_TEXT)) {
            command = COMM_COMMAND_CALIBRATE;
        }
        rx->length = 0u;
        rx->line[0] = 0u;
        if (rx->callback != NULL) {
            rx->callback(command, rx->user);
        }
        return 1;
    }

    if (rx->discarding) {
        /* 已超长的一行继续丢弃到换行为止，overflow_count 每个丢弃行只加 1。 */
        return COMM_ERR_LINE_TOO_LONG;
    }

    if (rx->length >= (size_t)COMM_RX_LINE_MAX - 1u) {
        rx->length = 0u;
        rx->discarding = true;
        rx->overflow_count++;
        return COMM_ERR_LINE_TOO_LONG;
    }

    rx->line[rx->length++] = byte;
    return 0;
}

int comm_format_sample(char *out, size_t out_size,
                       int16_t ax, int16_t ay, int16_t az,
                       int16_t gx, int16_t gy, int16_t gz,
                       float temperature_c)
{
    int n;
    if (out == NULL || out_size == 0u) {
        return COMM_ERR_PARAM;
    }
    n = snprintf(out, out_size, COMM_SAMPLE_FORMAT,
                 (int)ax, (int)ay, (int)az,
                 (int)gx, (int)gy, (int)gz,
                 (double)temperature_c);
    if (n < 0 || (size_t)n >= out_size) {
        return COMM_ERR_FORMAT;
    }
    return n;
}

int comm_send_text(const char *text)
{
    size_t length;
    if (text == NULL) {
        return COMM_ERR_PARAM;
    }
    length = strlen(text);
    if (length > 65535u) {
        return COMM_ERR_FORMAT;
    }
    return bsp_uart_send((const uint8_t *)text, (uint16_t)length);
}
