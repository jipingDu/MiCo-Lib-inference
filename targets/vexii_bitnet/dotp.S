#include "bnrv.h"
// For BitNet SIMD Below 8 elements, the arguments are the data themselves
.global __dotp8
__dotp8:
    DOTP8(a0, a0, a1) // Dot Product a0 = a(a0) * w(a1)
    ret

.global __dotp8x2
__dotp8x2:
    DOTP8X2(a0, a0, a1) // Dot Product a0 = a(a0) * w(a1)
    ret


.global __dotp8_n
__dotp8_n:
    mv   t5, a0
    mv   t6, a1
    li   t0, 0
    li   t1, 0
1:
    lb   a0, 0(t5)
    lb   a1, 0(t6)
    mul  a0, a0, a1
    add  t0, t0, a0
    addi t5, t5, 1
    addi t6, t6, 1
    addi t1, t1, 1
    blt  t1, a2, 1b
    mv   a0, t0
    ret
