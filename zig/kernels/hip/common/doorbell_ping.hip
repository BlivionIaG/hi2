#include "hix2_rdna.h"
#include "hix2_abi.h"

extern "C" __global__ __launch_bounds__(32)
void hix2_doorbell_ping(Hix2PingArgs args) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const uint64_t next = args.val + 1ull;
#if defined(HIX2_RDNA2)
    asm volatile(
        "global_store_dwordx2 %0, %1, off glc slc\n\t"
        "s_waitcnt_vscnt null, 0"
        :: "v"(args.out_va), "v"(next) : "memory");
#elif defined(HIX2_RDNA3)
    asm volatile(
        "global_store_b64 %0, %1, off glc slc\n\t"
        "s_waitcnt_vscnt null, 0"
        :: "v"(args.out_va), "v"(next) : "memory");
#else
    *reinterpret_cast<volatile uint64_t*>(args.out_va) = next;
#endif
}
