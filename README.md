# Bare-Metal ANSI C Neural Network Inference Engine (FP32 vs. INT8 Fixed-Point)

> **Zero-dependency C inference engine comparing `float` (FP32) vs. fixed-point `int8_t` (Q6 format with bit-shift scaling) across 100,000 runs for microcontroller deployment.**

## Measured Embedded Benchmark (100,000-Run Average)
| Engine Precision | Weight SRAM Footprint | Avg Latency / Inference | Throughput |
| :--- | :--- | :--- | :--- |
| **FP32 (`float`)** | 780 Bytes | **0.492 µs** | ~2.03M inf/sec |
| **INT8 (`int8_t` Fixed-Point)** | **252 Bytes (-67.7%)** | **0.579 µs** | ~1.73M inf/sec |

## Key Embedded Insights
* **Zero FPU Required:** Replaces floating-point division with single-cycle arithmetic bit-shifts (`acc >> 6`) and 32-bit integer accumulators (`int32_t`).
* **SRAM Savings:** Cuts static weight storage by **67.7%** (`780 B -> 252 B`), fitting inside ultra-constrained ARM Cortex-M SRAM budgets.

## How to Compile & Run
    gcc -O3 nn_inference.c -lm -o nn_inference && ./nn_inference
