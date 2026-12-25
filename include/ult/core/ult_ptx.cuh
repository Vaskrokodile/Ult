#ifndef ULT_CORE_ULT_PTX_CUH
#define ULT_CORE_ULT_PTX_CUH

#include <cstdint>

namespace ult {
namespace ptx {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <uint8_t ImmLut>
__device__ __forceinline__ uint32_t lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(d)
        : "r"(a), "r"(b), "r"(c), "n"(static_cast<int>(ImmLut)));
    return d;
}

__device__ __forceinline__ int32_t dp4a_s32(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;"
        : "=r"(d)
        : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint16_t cvt_rn_bf16_f32(float x) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

/* Packs lo -> bits [15:0], hi -> bits [31:16] via single hardware F2FP.BF16_V2.F32.
 * PTX operand order: cvt.rn.bf16x2.f32 d, a(high), b(low). */
__device__ __forceinline__ uint32_t cvt_rn_bf16x2_f32(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ float ex2_approx_ftz_f32(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float rcp_approx_ftz_f32(float x) {
    float out;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

/* Wave 48E: 1-SFU Ampere sigmoid via tanh.approx.f32 (0.5 + 0.5 * tanh(0.5 * x)). */
__device__ __forceinline__ float sigmoid_approx_f32(float x) {
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x));
    return fmaf(0.5f, th, 0.5f);
}

/* Wave 23: Hardware Ampere (sm_80+) single-instruction warp reductions. */
__device__ __forceinline__ uint32_t redux_sync_max_u32(uint32_t v) {
    uint32_t out;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(v));
    return out;
}

__device__ __forceinline__ int32_t redux_sync_add_s32(int32_t v) {
    int32_t out;
    asm("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(v));
    return out;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_l2_256(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void cp_async_ca_16_l2_256(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&dst)[4], const void* smem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&dst)[4], const void* smem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(smem_addr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    static_assert(N >= 0 && N <= 7, "cp.async.wait_group count must be in [0, 7]");
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const int32_t (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k16_s8(
    int32_t (&d)[4],
    const uint32_t (&a)[2],
    const uint32_t (&b)[1],
    const int32_t (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%7, %8, %9, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ void mma_m16n8k8_f16(
    float (&d)[4],
    const uint32_t (&a)[2],
    const uint32_t (&b)[1],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5}, "
        "{%6}, "
        "{%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]),
          "r"(b[0]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ uint4 ldg_u4(const void* ptr) {
    uint4 val;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint4 ldg_u4_cs(const void* ptr) {
    uint4 val;
    asm("ld.global.cs.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint2 ldg_u2_cs(const void* ptr) {
    uint2 val;
    asm("ld.global.cs.nc.v2.u32 {%0, %1}, [%2];"
        : "=r"(val.x), "=r"(val.y)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint32_t ldg_u32_cs(const void* ptr) {
    uint32_t val;
    asm("ld.global.cs.nc.u32 %0, [%1];"
        : "=r"(val)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint4 ldg_u4_l1_noalloc(const void* ptr) {
    uint4 val;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(ptr));
    return val;
}

/* Acquire-ordered GPU-scope load for lock-free atomic ticket grid barrier (sm_70+). */
__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
                 : "=r"(val)
                 : "l"(ptr)
                 : "memory");
    return val;
}

/* Release-ordered GPU-scope store for lock-free grid barrier (sm_70+). */
__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;"
                 :
                 : "l"(ptr), "r"(val)
                 : "memory");
}

/* Release-ordered GPU-scope atomic increment for ticket grid barrier (sm_70+). */
__device__ __forceinline__ uint32_t atom_add_release_gpu_u32(uint32_t* ptr, uint32_t inc) {
    uint32_t old;
    asm volatile("atom.global.release.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(inc)
                 : "memory");
    return old;
}

/* Acquire-Release GPU-scope atomic increment for sense-reversing grid barriers (sm_70+).
 * Guarantees the last arriver acquires all prior CTA writes before flipping sense. */
__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t inc) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(ptr), "r"(inc)
                 : "memory");
    return old;
}

/* Wave 38: Inline PTX warp-butterfly shuffles (avoids __shfl_xor_sync CALL trampolines). */
__device__ __forceinline__ float shfl_xor_sync_f32(uint32_t mask, float val, int lane_mask) {
    float out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, %3;"
                 : "=f"(out) : "f"(val), "r"(lane_mask), "r"(mask));
    return out;
}

__device__ __forceinline__ int32_t shfl_xor_sync_s32(uint32_t mask, int32_t val, int lane_mask) {
    int32_t out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, %3;"
                 : "=r"(out) : "r"(val), "r"(lane_mask), "r"(mask));
    return out;
}

__device__ __forceinline__ uint32_t shfl_xor_sync_u32(uint32_t mask, uint32_t val, int lane_mask) {
    uint32_t out;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, %3;"
                 : "=r"(out) : "r"(val), "r"(lane_mask), "r"(mask));
    return out;
}

#endif /* defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 */

} /* namespace ptx */
} /* namespace ult */

#endif /* ULT_CORE_ULT_PTX_CUH */
