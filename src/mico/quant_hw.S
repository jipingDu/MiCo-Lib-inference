#include "../../targets/vexii_soc/custom_asm.h"

.global quant_pack4_i8
# a0=v0, a1=v1, a2=v2, a3=v3 -> a0=packed uint32
quant_pack4_i8:
    quant_push_i8(a0)
    quant_push_i8(a1)
    quant_push_i8(a2)
    quant_push_i8(a3)
    quant_flush(a0)
    ret
