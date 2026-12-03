#pragma once
#include <stdint.h>
#include <math.h>
#include "weights.h"

struct Frame {
    float omega[4], mask[4], drive[4], brake[4], imu;
};

struct Edge {
    Frame window[21]{};
    unsigned head = 0, count = 0;
    float x[278]{}, h[24]{}, z[16]{}, y[3]{};

    const Frame& at(unsigned t) const {
        return window[(head + t) % 21];
    }

    // INT8 가중치, FP32 활성화. 동적 메모리 할당 없음
    static void dense(
        const float* x,
        float* out,
        int ni,
        int no,
        const int8_t* w,
        const float* scale,
        const float* bias,
        bool relu
    ) {
        for (int j = 0; j < no; j++) {
            float sum = 0;
            for (int i = 0; i < ni; i++)
                sum += x[i] * w[j * ni + i];
            float v = sum * scale[j] + bias[j];
            out[j] = relu && v < 0 ? 0 : v;
        }
    }

    bool push(const Frame& f, float* force) {
        window[head] = f;
        head = (head + 1) % 21;
        if (count < 21) count++;
        if (count < 21) return false;

        for (unsigned k = 0; k < 4; k++) {
            const Frame& last = at(20);
            float cur = last.omega[k], omega = 0, alpha = 0, valid = 0;
            unsigned i = 0;
            for (unsigned t = 0; t < 21; t++) {
                const Frame& a = at(t);
                omega += a.omega[k] * P0[t];
                alpha += a.omega[k] * P1[t];
                valid += a.mask[k];
                for (unsigned j = 0; j < 4; j++)
                    x[i++] = (a.omega[k ^ j] - cur) / 12.f;
                for (unsigned j = 0; j < 4; j++)
                    x[i++] = a.mask[k ^ j];
                for (unsigned j = 0; j < 4; j++)
                    x[i++] = (a.drive[k ^ j] - a.brake[k ^ j]) / 500.f;
                x[i++] = a.imu / 5.f;
            }

            float torque = last.drive[k] - last.brake[k];
            x[i++] = omega / 80.f;
            x[i++] = alpha / 120.f;
            x[i++] = torque / 500.f;
            x[i++] = valid / 21.f;
            x[i++] = last.imu / 5.f;

            dense(x, h, 278, 24, W0, S0, B0, true);
            dense(h, z, 24, 16, W1, S1, B1, true);
            dense(z, y, 16, 3, W2, S2, B2, false);
            force[k] = (torque - 1.25f * (alpha + 40.f * y[1]) - 12.f) / .31f + 250.f * y[2];
        }
        return true;
    }
};
