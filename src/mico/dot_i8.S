#ifdef __riscv
#include "../../targets/vexii_bitnet/bnrv.h"

.global dot_i8_32
# a0: ptr to q_int8 (32 x int8, 4-byte aligned)
# a1: ptr to k      (32 x int8, 4-byte aligned)
# returns a0: int32 dot product
dot_i8_32:
    lw   a2,  0(a0)
    lw   a3,  0(a1)
    DOTP8(a4, a2, a3)
    lw   a2,  4(a0)
    lw   a3,  4(a1)
    DOTP8(a5, a2, a3)
    add  a4, a4, a5
    lw   a2,  8(a0)
    lw   a3,  8(a1)
    DOTP8(a5, a2, a3)
    add  a4, a4, a5
    lw   a2, 12(a0)
    lw   a3, 12(a1)
    DOTP8(a5, a2, a3)
    add  a4, a4, a5
    lw   a2, 16(a0)
    lw   a3, 16(a1)
    DOTP8(a5, a2, a3)
    add  a4, a4, a5
    lw   a2, 20(a0)
    lw   a3, 20(a1)
    DOTP8(a5, a2, a3)
    add  a4, a4, a5
    lw   a2, 24(a0)
    lw   a3, 24(a1)
    DOTP8(a5, a2, a3)
    add  a4, a4, a5
    lw   a2, 28(a0)
    lw   a3, 28(a1)
    DOTP8(a5, a2, a3)
    add  a0, a4, a5
    ret

#endif
