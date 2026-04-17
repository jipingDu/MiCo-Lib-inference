#ifndef __riscv
#include <stdint.h>
int32_t dot_i8_32(const int8_t* q, const int8_t* k) {
    int32_t acc = 0;
    for (int i = 0; i < 32; i++)
        acc += (int32_t)q[i] * (int32_t)k[i];
    return acc;
}
#endif
