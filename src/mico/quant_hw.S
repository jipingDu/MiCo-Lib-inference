#ifdef __riscv
#include "../../targets/vexii_soc/custom_asm.h"

.global quant_hw_selftest
quant_hw_selftest:
    quant_flush(t0)
    li   t1, 1
    li   t2, 2
    li   t3, 3
    li   t4, 4
    quant_push_i8(t1)
    quant_push_i8(t2)
    quant_push_i8(t3)
    quant_push_i8(t4)
    quant_flush(a0)
    ret

.global quant_pack4_i8
# a0=v0, a1=v1, a2=v2, a3=v3 -> a0=result
quant_pack4_i8:
    quant_flush(t0)
    quant_push_i8(a0)
    quant_push_i8(a1)
    quant_push_i8(a2)
    quant_push_i8(a3)
    quant_flush(a0)
    ret

#endif
