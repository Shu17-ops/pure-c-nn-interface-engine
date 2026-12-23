#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#define IN_DIM  8
#define HID_DIM 16
#define OUT_DIM 3
#define RUNS    100000

// Pre-trained FP32 weights & biases (simulating exported microcontroller firmware headers)
static float W1_f[HID_DIM][IN_DIM];
static float b1_f[HID_DIM];
static float W2_f[OUT_DIM][HID_DIM];
static float b2_f[OUT_DIM];

// Quantized INT8 weights & INT32 biases (Fixed-Point Q7 format: scale = 1/64)
static int8_t  W1_q[HID_DIM][IN_DIM];
static int32_t b1_q[HID_DIM];
static int8_t  W2_q[OUT_DIM][HID_DIM];
static int32_t b2_q[OUT_DIM];

void init_and_quantize_weights(void) {
    for (int i = 0; i < HID_DIM; i++) {
        b1_f[i] = 0.05f * (i % 3 - 1);
        b1_q[i] = (int32_t)roundf(b1_f[i] * 64.0f * 64.0f);
        for (int j = 0; j < IN_DIM; j++) {
            W1_f[i][j] = 0.25f * sinf((float)(i * IN_DIM + j + 1));
            W1_q[i][j] = (int8_t)roundf(W1_f[i][j] * 64.0f);
        }
    }
    for (int i = 0; i < OUT_DIM; i++) {
        b2_f[i] = 0.02f * (i - 1);
        b2_q[i] = (int32_t)roundf(b2_f[i] * 64.0f * 64.0f);
        for (int j = 0; j < HID_DIM; j++) {
            W2_f[i][j] = 0.30f * cosf((float)(i * HID_DIM + j + 1));
            W2_q[i][j] = (int8_t)roundf(W2_f[i][j] * 64.0f);
        }
    }
}

// 1. Floating-Point (FP32) Forward Pass
int infer_fp32(const float x[IN_DIM], float out[OUT_DIM]) {
    float hid[HID_DIM];
    for (int i = 0; i < HID_DIM; i++) {
        float acc = b1_f[i];
        for (int j = 0; j < IN_DIM; j++) acc += W1_f[i][j] * x[j];
        hid[i] = (acc > 0.0f) ? acc : 0.0f; // ReLU
    }
    int best = 0;
    for (int i = 0; i < OUT_DIM; i++) {
        float acc = b2_f[i];
        for (int j = 0; j < HID_DIM; j++) acc += W2_f[i][j] * hid[j];
        out[i] = acc;
        if (out[i] > out[best]) best = i;
    }
    return best;
}

// 2. Pure Integer Fixed-Point (INT8) Forward Pass (Zero Floating-Point Math!)
int infer_int8(const int8_t x[IN_DIM], int32_t out[OUT_DIM]) {
    int8_t hid[HID_DIM];
    for (int i = 0; i < HID_DIM; i++) {
        int32_t acc = b1_q[i];
        for (int j = 0; j < IN_DIM; j++) acc += (int32_t)W1_q[i][j] * (int32_t)x[j];
        int32_t scaled = acc >> 6; // Bit-shift divide by 64 (replaces float division!)
        if (scaled < 0) scaled = 0;
        if (scaled > 127) scaled = 127;
        hid[i] = (int8_t)scaled;
    }
    int best = 0;
    for (int i = 0; i < OUT_DIM; i++) {
        int32_t acc = b2_q[i];
        for (int j = 0; j < HID_DIM; j++) acc += (int32_t)W2_q[i][j] * (int32_t)hid[j];
        out[i] = acc >> 6;
        if (out[i] > out[best]) best = i;
    }
    return best;
}

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

int main(void) {
    init_and_quantize_weights();
    float x_f[IN_DIM] = {0.85f, -0.42f, 0.15f, 0.91f, -0.73f, 0.33f, 0.60f, -0.18f};
    int8_t x_q[IN_DIM];
    for (int j = 0; j < IN_DIM; j++) x_q[j] = (int8_t)roundf(x_f[j] * 64.0f);

    float out_f[OUT_DIM];
    int32_t out_q[OUT_DIM];
    volatile int cls_f = 0, cls_q = 0;

    double t0 = now_us();
    for (int r = 0; r < RUNS; r++) cls_f = infer_fp32(x_f, out_f);
    double fp32_us = (now_us() - t0) / RUNS;

    double t1 = now_us();
    for (int r = 0; r < RUNS; r++) cls_q = infer_int8(x_q, out_q);
    double int8_us = (now_us() - t1) / RUNS;

    size_t mem_fp32 = sizeof(W1_f) + sizeof(b1_f) + sizeof(W2_f) + sizeof(b2_f);
    size_t mem_int8 = sizeof(W1_q) + sizeof(b1_q) + sizeof(W2_q) + sizeof(b2_q);

    printf("\n=== BARE-METAL ANSI C EDGE AI BENCHMARK (100,000 RUNS) ===\n");
    printf("FP32 Engine | Weight RAM: %4zu Bytes | Latency: %.3f us/inf | Pred Class: %d\n", mem_fp32, fp32_us, cls_f);
    printf("INT8 Engine | Weight RAM: %4zu Bytes | Latency: %.3f us/inf | Pred Class: %d\n", mem_int8, int8_us, cls_q);
    printf("RAM Reduction: %.1f%% | Class Match: %s\n", (1.0 - (double)mem_int8/mem_fp32)*100.0, (cls_f == cls_q) ? "EXACT MATCH" : "MISMATCH");
    return 0;
}
