#ifndef ULT_BIN_ENGINE_DRIVER_HPP
#define ULT_BIN_ENGINE_DRIVER_HPP

#include <cstddef>
#include <cstdint>

namespace ult::bin {

using CUresult   = int;
using CUdevice   = int;
using CUcontext  = void*;
using CUmodule   = void*;
using CUfunction = void*;
using CUstream   = void*;
using CUevent    = void*;
using CUgraph    = void*;
using CUgraphExec = void*;
using CUdeviceptr = uint64_t;

static constexpr CUresult kCudaSuccess = 0;

/* Pure Win32 nvcuda.dll Driver API runtime — ZERO cudart64_*.dll, ZERO NVRTC, ZERO Python! */
class DriverEngine {
public:
    DriverEngine() = default;
    ~DriverEngine();

    DriverEngine(const DriverEngine&) = delete;
    DriverEngine& operator=(const DriverEngine&) = delete;

    bool init(int device_ordinal = 0);
    bool load_embedded_cubin(const void* image, size_t image_size, double* out_load_us = nullptr);
    CUfunction get_function(const char* name) const;

    CUdeviceptr alloc(size_t bytes) const;
    void        free(CUdeviceptr ptr) const;
    bool        memcpy_htod(CUdeviceptr dst, const void* src, size_t bytes) const;
    bool        memcpy_dtoh(void* dst, CUdeviceptr src, size_t bytes) const;
    bool        memset_d8(CUdeviceptr dst, uint8_t val, size_t bytes) const;

    bool launch(
        CUfunction fn,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint32_t bx, uint32_t by, uint32_t bz,
        uint32_t smem_bytes,
        CUstream stream,
        void**   params
    ) const;

    CUstream create_stream() const;
    void     destroy_stream(CUstream s) const;
    bool     stream_sync(CUstream s) const;

    CUevent create_event() const;
    void    destroy_event(CUevent e) const;
    bool    event_record(CUevent e, CUstream s) const;
    bool    event_sync(CUevent e) const;
    float   event_elapsed_ms(CUevent start, CUevent stop) const;

    bool        begin_capture(CUstream s) const;
    CUgraph     end_capture(CUstream s) const;
    CUgraphExec instantiate_graph(CUgraph g) const;
    bool        launch_graph(CUgraphExec exec, CUstream s) const;
    void        destroy_graph(CUgraph g) const;
    void        destroy_graph_exec(CUgraphExec exec) const;

    void cleanup();
    bool ready() const { return ready_; }
    int device_sms() const { return sms_; }
    const char* device_name() const { return dev_name_; }

private:
    bool        ready_ = false;
    void*       dll_ = nullptr;
    CUdevice    dev_ = 0;
    CUcontext   ctx_ = nullptr;
    CUmodule    mod_ = nullptr;
    int         sms_ = 0;
    char        dev_name_[256] = {0};

    CUresult (*cuInit_)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet_)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName_)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute_)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain_)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent_)(CUcontext) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease_)(CUdevice) = nullptr;
    CUresult (*cuModuleLoadDataEx_)(CUmodule*, const void*, unsigned int, int*, void**) = nullptr;
    CUresult (*cuModuleUnload_)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction_)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemAlloc_)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD_)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH_)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemsetD8_)(CUdeviceptr, uint8_t, size_t) = nullptr;
    CUresult (*cuLaunchKernel_)(CUfunction, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, CUstream, void**, void**) = nullptr;
    CUresult (*cuStreamCreate_)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy_)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize_)(CUstream) = nullptr;
    CUresult (*cuEventCreate_)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy_)(CUevent) = nullptr;
    CUresult (*cuEventRecord_)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventSynchronize_)(CUevent) = nullptr;
    CUresult (*cuEventElapsedTime_)(float*, CUevent, CUevent) = nullptr;
    CUresult (*cuStreamBeginCapture_)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture_)(CUstream, CUgraph*) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags_)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    CUresult (*cuGraphLaunch_)(CUgraphExec, CUstream) = nullptr;
    CUresult (*cuGraphDestroy_)(CUgraph) = nullptr;
    CUresult (*cuGraphExecDestroy_)(CUgraphExec) = nullptr;
};

} /* namespace ult::bin */

#endif /* ULT_BIN_ENGINE_DRIVER_HPP */
