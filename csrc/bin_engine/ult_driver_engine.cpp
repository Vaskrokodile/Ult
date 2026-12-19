#include "ult_driver_engine.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstdio>

namespace ult::bin {

namespace {

template <typename Fn>
bool load_sym(void* dll, const char* name, Fn& out) {
    FARPROC p = GetProcAddress(static_cast<HMODULE>(dll), name);
    if (!p) {
        std::fprintf(stderr, "[DriverEngine] Missing nvcuda.dll symbol: %s\n", name);
        return false;
    }
    out = reinterpret_cast<Fn>(p);
    return true;
}

} /* namespace */

void DriverEngine::cleanup() {
    if (mod_ && cuModuleUnload_) {
        cuModuleUnload_(mod_);
        mod_ = nullptr;
    }
    if (ctx_ && cuDevicePrimaryCtxRelease_) {
        cuDevicePrimaryCtxRelease_(dev_);
        ctx_ = nullptr;
    }
    if (dll_) {
        FreeLibrary(static_cast<HMODULE>(dll_));
        dll_ = nullptr;
    }
    ready_ = false;
    sms_   = 0;
    dev_name_[0] = '\0';
}

DriverEngine::~DriverEngine() {
    cleanup();
}

bool DriverEngine::init(int device_ordinal) {
    cleanup();
    dll_ = static_cast<void*>(LoadLibraryA("nvcuda.dll"));
    if (!dll_) {
        std::fprintf(stderr, "[DriverEngine] Failed to load nvcuda.dll\n");
        return false;
    }

    bool ok = true;
    ok = ok && load_sym(dll_, "cuInit",                      cuInit_);
    ok = ok && load_sym(dll_, "cuDeviceGet",                 cuDeviceGet_);
    ok = ok && load_sym(dll_, "cuDeviceGetName",             cuDeviceGetName_);
    ok = ok && load_sym(dll_, "cuDeviceGetAttribute",        cuDeviceGetAttribute_);
    ok = ok && load_sym(dll_, "cuDevicePrimaryCtxRetain",    cuDevicePrimaryCtxRetain_);
    ok = ok && load_sym(dll_, "cuCtxSetCurrent",             cuCtxSetCurrent_);
    ok = ok && load_sym(dll_, "cuDevicePrimaryCtxRelease",   cuDevicePrimaryCtxRelease_);
    ok = ok && load_sym(dll_, "cuModuleLoadDataEx",          cuModuleLoadDataEx_);
    ok = ok && load_sym(dll_, "cuModuleUnload",              cuModuleUnload_);
    ok = ok && load_sym(dll_, "cuModuleGetFunction",         cuModuleGetFunction_);
    ok = ok && load_sym(dll_, "cuMemAlloc_v2",               cuMemAlloc_);
    ok = ok && load_sym(dll_, "cuMemFree_v2",                cuMemFree_);
    ok = ok && load_sym(dll_, "cuMemcpyHtoD_v2",             cuMemcpyHtoD_);
    ok = ok && load_sym(dll_, "cuMemcpyDtoH_v2",             cuMemcpyDtoH_);
    ok = ok && load_sym(dll_, "cuMemsetD8_v2",               cuMemsetD8_);
    ok = ok && load_sym(dll_, "cuLaunchKernel",              cuLaunchKernel_);
    ok = ok && load_sym(dll_, "cuStreamCreate",              cuStreamCreate_);
    ok = ok && load_sym(dll_, "cuStreamDestroy_v2",          cuStreamDestroy_);
    ok = ok && load_sym(dll_, "cuStreamSynchronize",         cuStreamSynchronize_);
    ok = ok && load_sym(dll_, "cuEventCreate",               cuEventCreate_);
    ok = ok && load_sym(dll_, "cuEventDestroy_v2",           cuEventDestroy_);
    ok = ok && load_sym(dll_, "cuEventRecord",               cuEventRecord_);
    ok = ok && load_sym(dll_, "cuEventSynchronize",          cuEventSynchronize_);
    ok = ok && load_sym(dll_, "cuEventElapsedTime",          cuEventElapsedTime_);
    ok = ok && load_sym(dll_, "cuStreamBeginCapture_v2",     cuStreamBeginCapture_);
    ok = ok && load_sym(dll_, "cuStreamEndCapture",          cuStreamEndCapture_);
    ok = ok && load_sym(dll_, "cuGraphInstantiateWithFlags", cuGraphInstantiateWithFlags_);
    ok = ok && load_sym(dll_, "cuGraphLaunch",               cuGraphLaunch_);
    ok = ok && load_sym(dll_, "cuGraphDestroy",              cuGraphDestroy_);
    ok = ok && load_sym(dll_, "cuGraphExecDestroy",          cuGraphExecDestroy_);
    if (!ok) { cleanup(); return false; }

    auto chk = [](CUresult r, const char* what) -> bool {
        if (r != kCudaSuccess) {
            std::fprintf(stderr, "[DriverEngine] %s failed (CUresult=%d)\n", what, r);
            return false;
        }
        return true;
    };

    if (!chk(cuInit_(0), "cuInit")) { cleanup(); return false; }
    if (!chk(cuDeviceGet_(&dev_, device_ordinal), "cuDeviceGet")) { cleanup(); return false; }
    if (!chk(cuDeviceGetName_(dev_name_, static_cast<int>(sizeof(dev_name_)), dev_), "cuDeviceGetName")) { cleanup(); return false; }
    /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT == 16 */
    if (!chk(cuDeviceGetAttribute_(&sms_, 16, dev_), "cuDeviceGetAttribute")) { cleanup(); return false; }
    if (!chk(cuDevicePrimaryCtxRetain_(&ctx_, dev_), "cuDevicePrimaryCtxRetain")) { cleanup(); return false; }
    if (!chk(cuCtxSetCurrent_(ctx_), "cuCtxSetCurrent")) { cleanup(); return false; }
    ready_ = true;
    return true;
}

bool DriverEngine::load_embedded_cubin(const void* image, size_t image_size, double* out_load_us) {
    if (!ready_ || !image || image_size < 64) return false;
    if (mod_ && cuModuleUnload_) {
        cuModuleUnload_(mod_);
        mod_ = nullptr;
    }
    LARGE_INTEGER freq{}, t0{}, t1{};
    const bool have_qpc = (QueryPerformanceFrequency(&freq) != 0) && (freq.QuadPart > 0);
    if (have_qpc) QueryPerformanceCounter(&t0);
    const CUresult r = cuModuleLoadDataEx_(&mod_, image, 0, nullptr, nullptr);
    if (have_qpc) QueryPerformanceCounter(&t1);
    if (out_load_us) {
        *out_load_us = have_qpc
            ? (static_cast<double>(t1.QuadPart - t0.QuadPart) * 1.0e6 / static_cast<double>(freq.QuadPart))
            : 0.0;
    }
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuModuleLoadDataEx failed (CUresult=%d)\n", r);
        mod_ = nullptr;
        return false;
    }
    return true;
}

CUfunction DriverEngine::get_function(const char* name) const {
    CUfunction fn = nullptr;
    if (!ready_ || !mod_ || !name) return nullptr;
    const CUresult r = cuModuleGetFunction_(&fn, mod_, name);
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuModuleGetFunction(%s) failed (CUresult=%d)\n", name, r);
        return nullptr;
    }
    return fn;
}

CUdeviceptr DriverEngine::alloc(size_t bytes) const {
    if (!ready_ || bytes == 0u) return 0;
    CUdeviceptr ptr = 0;
    const CUresult r = cuMemAlloc_(&ptr, bytes);
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuMemAlloc(%zu) failed (CUresult=%d)\n", bytes, r);
        return 0;
    }
    return ptr;
}

void DriverEngine::free(CUdeviceptr ptr) const {
    if (ptr && cuMemFree_) cuMemFree_(ptr);
}

bool DriverEngine::memcpy_htod(CUdeviceptr dst, const void* src, size_t bytes) const {
    if (!ready_ || !dst || !src || bytes == 0u) return false;
    const CUresult r = cuMemcpyHtoD_(dst, src, bytes);
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuMemcpyHtoD failed (CUresult=%d)\n", r);
        return false;
    }
    return true;
}

bool DriverEngine::memcpy_dtoh(void* dst, CUdeviceptr src, size_t bytes) const {
    if (!ready_ || !dst || !src || bytes == 0u) return false;
    const CUresult r = cuMemcpyDtoH_(dst, src, bytes);
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuMemcpyDtoH failed (CUresult=%d)\n", r);
        return false;
    }
    return true;
}

bool DriverEngine::memset_d8(CUdeviceptr dst, uint8_t val, size_t bytes) const {
    if (!ready_ || !dst || bytes == 0u) return false;
    const CUresult r = cuMemsetD8_(dst, val, bytes);
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuMemsetD8 failed (CUresult=%d)\n", r);
        return false;
    }
    return true;
}

bool DriverEngine::launch(
    CUfunction fn,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t smem_bytes,
    CUstream stream,
    void**   params
) const {
    if (!ready_ || !fn || gx == 0u || gy == 0u || gz == 0u || bx == 0u || by == 0u || bz == 0u) {
        return false;
    }
    const CUresult r = cuLaunchKernel_(fn, gx, gy, gz, bx, by, bz, smem_bytes, stream, params, nullptr);
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuLaunchKernel failed (CUresult=%d)\n", r);
        return false;
    }
    return true;
}

CUstream DriverEngine::create_stream() const {
    if (!ready_) return nullptr;
    CUstream s = nullptr;
    const CUresult r = cuStreamCreate_(&s, 0);
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuStreamCreate failed (CUresult=%d)\n", r);
        return nullptr;
    }
    return s;
}

void DriverEngine::destroy_stream(CUstream s) const {
    if (s && cuStreamDestroy_) cuStreamDestroy_(s);
}

bool DriverEngine::stream_sync(CUstream s) const {
    if (!ready_) return false;
    return cuStreamSynchronize_(s) == kCudaSuccess;
}

CUevent DriverEngine::create_event() const {
    if (!ready_) return nullptr;
    CUevent e = nullptr;
    const CUresult r = cuEventCreate_(&e, 0);
    if (r != kCudaSuccess) {
        std::fprintf(stderr, "[DriverEngine] cuEventCreate failed (CUresult=%d)\n", r);
        return nullptr;
    }
    return e;
}

void DriverEngine::destroy_event(CUevent e) const {
    if (e && cuEventDestroy_) cuEventDestroy_(e);
}

bool DriverEngine::event_record(CUevent e, CUstream s) const {
    if (!ready_ || !e) return false;
    return cuEventRecord_(e, s) == kCudaSuccess;
}

bool DriverEngine::event_sync(CUevent e) const {
    if (!ready_ || !e) return false;
    return cuEventSynchronize_(e) == kCudaSuccess;
}

float DriverEngine::event_elapsed_ms(CUevent start, CUevent stop) const {
    if (!ready_ || !start || !stop) return -1.0f;
    float ms = -1.0f;
    if (cuEventElapsedTime_(&ms, start, stop) != kCudaSuccess) return -1.0f;
    return ms;
}

bool DriverEngine::begin_capture(CUstream s) const {
    if (!ready_) return false;
    /* CU_STREAM_CAPTURE_MODE_GLOBAL == 0 */
    return cuStreamBeginCapture_(s, 0) == kCudaSuccess;
}

CUgraph DriverEngine::end_capture(CUstream s) const {
    if (!ready_) return nullptr;
    CUgraph g = nullptr;
    if (cuStreamEndCapture_(s, &g) != kCudaSuccess) return nullptr;
    return g;
}

CUgraphExec DriverEngine::instantiate_graph(CUgraph g) const {
    if (!ready_ || !g) return nullptr;
    CUgraphExec ex = nullptr;
    if (cuGraphInstantiateWithFlags_(&ex, g, 0ull) != kCudaSuccess) return nullptr;
    return ex;
}

bool DriverEngine::launch_graph(CUgraphExec exec, CUstream s) const {
    if (!ready_ || !exec) return false;
    return cuGraphLaunch_(exec, s) == kCudaSuccess;
}

void DriverEngine::destroy_graph(CUgraph g) const {
    if (g && cuGraphDestroy_) cuGraphDestroy_(g);
}

void DriverEngine::destroy_graph_exec(CUgraphExec exec) const {
    if (exec && cuGraphExecDestroy_) cuGraphExecDestroy_(exec);
}

} /* namespace ult::bin */
