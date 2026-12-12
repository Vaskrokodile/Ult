//! Zero-dependency direct Windows `nvcuda.dll` CUDA Driver API FFI wrapper.
//!
//! Dynamically loads `nvcuda.dll` at runtime via `kernel32.dll` (`LoadLibraryA` / `GetProcAddress`),
//! requiring zero external crates and zero link-time CUDA SDK libraries.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_void, CStr, CString};
use std::ptr;

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUevent = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CU_STREAM_NON_BLOCKING: u32 = 1;
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: i32 = 0;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: i32 = 2;
pub const CU_EVENT_DEFAULT: u32 = 0;
pub const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const i8) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const i8) -> *mut c_void;
}

type FnCuInit = unsafe extern "C" fn(u32) -> CUresult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CUdevice, i32) -> CUresult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut u8, i32, CUdevice) -> CUresult;
type FnCuCtxCreateV2 = unsafe extern "C" fn(*mut CUcontext, u32, CUdevice) -> CUresult;
type FnCuCtxDestroyV2 = unsafe extern "C" fn(CUcontext) -> CUresult;
type FnCuCtxSetLimit = unsafe extern "C" fn(i32, usize) -> CUresult;
type FnCuGetErrorName = unsafe extern "C" fn(CUresult, *mut *const i8) -> CUresult;
type FnCuGetErrorString = unsafe extern "C" fn(CUresult, *mut *const i8) -> CUresult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnCuModuleUnload = unsafe extern "C" fn(CUmodule) -> CUresult;
type FnCuModuleGetFunction = unsafe extern "C" fn(*mut CUfunction, CUmodule, *const i8) -> CUresult;
type FnCuMemAllocV2 = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFreeV2 = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type FnCuMemHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> CUresult;
type FnCuMemHostGetDevicePointerV2 =
    unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, u32) -> CUresult;
type FnCuMemFreeHost = unsafe extern "C" fn(*mut c_void) -> CUresult;
type FnCuMemGetInfoV2 = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;
type FnCuMemcpyHtoDV2 = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoHV2 = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuMemcpyDtoDAsyncV2 =
    unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult;
type FnCuMemcpyHtoDAsyncV2 =
    unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
type FnCuMemcpyDtoHAsyncV2 =
    unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
type FnCuMemsetD8V2 = unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult;
type FnCuMemsetD32Async = unsafe extern "C" fn(CUdeviceptr, u32, usize, CUstream) -> CUresult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CUstream, u32) -> CUresult;
type FnCuStreamDestroyV2 = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuStreamSynchronize = unsafe extern "C" fn(CUstream) -> CUresult;
type FnCuStreamSetAttribute = unsafe extern "C" fn(CUstream, i32, *const c_void) -> CUresult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CUfunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnCuStreamBeginCaptureV2 = unsafe extern "C" fn(CUstream, i32) -> CUresult;
type FnCuStreamEndCapture = unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult;
type FnCuGraphInstantiateV2 = unsafe extern "C" fn(
    *mut CUgraphExec,
    CUgraph,
    *mut *mut c_void,
    *mut i8,
    usize,
) -> CUresult;
type FnCuGraphLaunch = unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult;
type FnCuGraphExecDestroy = unsafe extern "C" fn(CUgraphExec) -> CUresult;
type FnCuGraphDestroy = unsafe extern "C" fn(CUgraph) -> CUresult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CUevent, u32) -> CUresult;
type FnCuEventDestroyV2 = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventRecord = unsafe extern "C" fn(CUevent, CUstream) -> CUresult;
type FnCuEventSynchronize = unsafe extern "C" fn(CUevent) -> CUresult;
type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult;

#[repr(C)]
struct CUaccessPolicyWindow {
    base_ptr: *mut c_void,
    num_bytes: usize,
    hit_ratio: f32,
    hit_prop: i32,
    miss_prop: i32,
    _pad: [u8; 32],
}

pub struct CudaDriver {
    _dll: *mut c_void,
    cuInit: FnCuInit,
    cuDeviceGet: FnCuDeviceGet,
    cuDeviceGetName: FnCuDeviceGetName,
    cuCtxCreate_v2: FnCuCtxCreateV2,
    cuCtxDestroy_v2: FnCuCtxDestroyV2,
    cuCtxSetLimit: Option<FnCuCtxSetLimit>,
    cuGetErrorName: FnCuGetErrorName,
    cuGetErrorString: FnCuGetErrorString,
    cuModuleLoadData: FnCuModuleLoadData,
    cuModuleUnload: FnCuModuleUnload,
    cuModuleGetFunction: FnCuModuleGetFunction,
    cuMemAlloc_v2: FnCuMemAllocV2,
    cuMemFree_v2: FnCuMemFreeV2,
    cuMemHostAlloc: Option<FnCuMemHostAlloc>,
    cuMemHostGetDevicePointer_v2: Option<FnCuMemHostGetDevicePointerV2>,
    cuMemFreeHost: Option<FnCuMemFreeHost>,
    cuMemGetInfo_v2: Option<FnCuMemGetInfoV2>,
    cuMemcpyHtoD_v2: FnCuMemcpyHtoDV2,
    cuMemcpyDtoH_v2: FnCuMemcpyDtoHV2,
    cuMemcpyDtoDAsync_v2: FnCuMemcpyDtoDAsyncV2,
    cuMemcpyHtoDAsync_v2: FnCuMemcpyHtoDAsyncV2,
    cuMemcpyDtoHAsync_v2: FnCuMemcpyDtoHAsyncV2,
    cuMemsetD8_v2: FnCuMemsetD8V2,
    cuMemsetD32Async: FnCuMemsetD32Async,
    cuStreamCreate: FnCuStreamCreate,
    cuStreamDestroy_v2: FnCuStreamDestroyV2,
    cuStreamSynchronize: FnCuStreamSynchronize,
    cuStreamSetAttribute: Option<FnCuStreamSetAttribute>,
    cuLaunchKernel: FnCuLaunchKernel,
    cuStreamBeginCapture_v2: FnCuStreamBeginCaptureV2,
    cuStreamEndCapture: FnCuStreamEndCapture,
    cuGraphInstantiateWithFlags: Option<FnCuGraphInstantiateWithFlags>,
    cuGraphInstantiate_v2: Option<FnCuGraphInstantiateV2>,
    cuGraphLaunch: FnCuGraphLaunch,
    cuGraphExecDestroy: FnCuGraphExecDestroy,
    cuGraphDestroy: FnCuGraphDestroy,
    cuEventCreate: FnCuEventCreate,
    cuEventDestroy_v2: FnCuEventDestroyV2,
    cuEventRecord: FnCuEventRecord,
    cuEventSynchronize: FnCuEventSynchronize,
    cuEventElapsedTime: FnCuEventElapsedTime,
}

unsafe fn load_sym<T>(dll: *mut c_void, name: &[u8]) -> Result<T, String> {
    let p = GetProcAddress(dll, name.as_ptr() as *const i8);
    if p.is_null() {
        let s = CStr::from_bytes_with_nul(name)
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "<invalid>".to_string());
        return Err(format!("Missing symbol `{}` in nvcuda.dll", s));
    }
    Ok(std::mem::transmute_copy(&p))
}

unsafe fn load_sym_opt<T>(dll: *mut c_void, name: &[u8]) -> Option<T> {
    let p = GetProcAddress(dll, name.as_ptr() as *const i8);
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&p))
    }
}

impl CudaDriver {
    pub fn load() -> Result<Self, String> {
        unsafe {
            let dll = LoadLibraryA(b"nvcuda.dll\0".as_ptr() as *const i8);
            if dll.is_null() {
                return Err("Failed to LoadLibraryA(\"nvcuda.dll\")".to_string());
            }
            let cuGraphInstantiateWithFlags =
                load_sym_opt(dll, b"cuGraphInstantiateWithFlags\0");
            let cuGraphInstantiate_v2 = load_sym_opt(dll, b"cuGraphInstantiate_v2\0");
            if cuGraphInstantiateWithFlags.is_none() && cuGraphInstantiate_v2.is_none() {
                return Err(
                    "Neither cuGraphInstantiateWithFlags nor cuGraphInstantiate_v2 found in nvcuda.dll"
                        .to_string(),
                );
            }
            Ok(Self {
                _dll: dll,
                cuInit: load_sym(dll, b"cuInit\0")?,
                cuDeviceGet: load_sym(dll, b"cuDeviceGet\0")?,
                cuDeviceGetName: load_sym(dll, b"cuDeviceGetName\0")?,
                cuCtxCreate_v2: load_sym(dll, b"cuCtxCreate_v2\0")?,
                cuCtxDestroy_v2: load_sym(dll, b"cuCtxDestroy_v2\0")?,
                cuCtxSetLimit: load_sym_opt(dll, b"cuCtxSetLimit\0"),
                cuGetErrorName: load_sym(dll, b"cuGetErrorName\0")?,
                cuGetErrorString: load_sym(dll, b"cuGetErrorString\0")?,
                cuModuleLoadData: load_sym(dll, b"cuModuleLoadData\0")?,
                cuModuleUnload: load_sym(dll, b"cuModuleUnload\0")?,
                cuModuleGetFunction: load_sym(dll, b"cuModuleGetFunction\0")?,
                cuMemAlloc_v2: load_sym(dll, b"cuMemAlloc_v2\0")?,
                cuMemFree_v2: load_sym(dll, b"cuMemFree_v2\0")?,
                cuMemHostAlloc: load_sym_opt(dll, b"cuMemHostAlloc\0"),
                cuMemHostGetDevicePointer_v2: load_sym_opt(dll, b"cuMemHostGetDevicePointer_v2\0"),
                cuMemFreeHost: load_sym_opt(dll, b"cuMemFreeHost\0"),
                cuMemGetInfo_v2: load_sym_opt(dll, b"cuMemGetInfo_v2\0"),
                cuMemcpyHtoD_v2: load_sym(dll, b"cuMemcpyHtoD_v2\0")?,
                cuMemcpyDtoH_v2: load_sym(dll, b"cuMemcpyDtoH_v2\0")?,
                cuMemcpyDtoDAsync_v2: load_sym(dll, b"cuMemcpyDtoDAsync_v2\0")?,
                cuMemcpyHtoDAsync_v2: load_sym(dll, b"cuMemcpyHtoDAsync_v2\0")?,
                cuMemcpyDtoHAsync_v2: load_sym(dll, b"cuMemcpyDtoHAsync_v2\0")?,
                cuMemsetD8_v2: load_sym(dll, b"cuMemsetD8_v2\0")?,
                cuMemsetD32Async: load_sym(dll, b"cuMemsetD32Async\0")?,
                cuStreamCreate: load_sym(dll, b"cuStreamCreate\0")?,
                cuStreamDestroy_v2: load_sym(dll, b"cuStreamDestroy_v2\0")?,
                cuStreamSynchronize: load_sym(dll, b"cuStreamSynchronize\0")?,
                cuStreamSetAttribute: load_sym_opt(dll, b"cuStreamSetAttribute\0"),
                cuLaunchKernel: load_sym(dll, b"cuLaunchKernel\0")?,
                cuStreamBeginCapture_v2: load_sym(dll, b"cuStreamBeginCapture_v2\0")?,
                cuStreamEndCapture: load_sym(dll, b"cuStreamEndCapture\0")?,
                cuGraphInstantiateWithFlags,
                cuGraphInstantiate_v2,
                cuGraphLaunch: load_sym(dll, b"cuGraphLaunch\0")?,
                cuGraphExecDestroy: load_sym(dll, b"cuGraphExecDestroy\0")?,
                cuGraphDestroy: load_sym(dll, b"cuGraphDestroy\0")?,
                cuEventCreate: load_sym(dll, b"cuEventCreate\0")?,
                cuEventDestroy_v2: load_sym(dll, b"cuEventDestroy_v2\0")?,
                cuEventRecord: load_sym(dll, b"cuEventRecord\0")?,
                cuEventSynchronize: load_sym(dll, b"cuEventSynchronize\0")?,
                cuEventElapsedTime: load_sym(dll, b"cuEventElapsedTime\0")?,
            })
        }
    }

    #[inline]
    pub fn check(&self, status: CUresult, ctx: &str) -> Result<(), String> {
        if status == CUDA_SUCCESS {
            return Ok(());
        }
        unsafe {
            let mut name_ptr: *const i8 = ptr::null();
            let mut desc_ptr: *const i8 = ptr::null();
            (self.cuGetErrorName)(status, &mut name_ptr);
            (self.cuGetErrorString)(status, &mut desc_ptr);
            let name = if name_ptr.is_null() {
                "UNKNOWN".to_string()
            } else {
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
            };
            let desc = if desc_ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(desc_ptr).to_string_lossy().into_owned()
            };
            Err(format!(
                "CUDA Driver error ({} {}: {}) during {}",
                status, name, desc, ctx
            ))
        }
    }

    pub fn init(&self) -> Result<(), String> {
        let st = unsafe { (self.cuInit)(0) };
        self.check(st, "cuInit")
    }

    pub fn device_get(&self, ordinal: i32) -> Result<CUdevice, String> {
        let mut dev: CUdevice = 0;
        let st = unsafe { (self.cuDeviceGet)(&mut dev, ordinal) };
        self.check(st, "cuDeviceGet")?;
        Ok(dev)
    }

    pub fn device_name(&self, dev: CUdevice) -> Result<String, String> {
        let mut buf = [0u8; 256];
        let st = unsafe { (self.cuDeviceGetName)(buf.as_mut_ptr(), buf.len() as i32, dev) };
        self.check(st, "cuDeviceGetName")?;
        let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..nul]).into_owned())
    }

    pub fn ctx_create(&self, dev: CUdevice) -> Result<CUcontext, String> {
        let mut ctx: CUcontext = ptr::null_mut();
        let st = unsafe { (self.cuCtxCreate_v2)(&mut ctx, 0, dev) };
        self.check(st, "cuCtxCreate_v2")?;
        Ok(ctx)
    }

    pub fn ctx_destroy(&self, ctx: CUcontext) -> Result<(), String> {
        let st = unsafe { (self.cuCtxDestroy_v2)(ctx) };
        self.check(st, "cuCtxDestroy_v2")
    }

    pub fn module_load_data(&self, ptx: &[u8]) -> Result<CUmodule, String> {
        let mut owned;
        let ptr_data = if ptx.last().copied() == Some(0) {
            ptx.as_ptr()
        } else {
            owned = Vec::with_capacity(ptx.len() + 1);
            owned.extend_from_slice(ptx);
            owned.push(0);
            owned.as_ptr()
        };
        let mut module: CUmodule = ptr::null_mut();
        let st = unsafe { (self.cuModuleLoadData)(&mut module, ptr_data as *const c_void) };
        self.check(st, "cuModuleLoadData")?;
        Ok(module)
    }

    pub fn module_unload(&self, module: CUmodule) -> Result<(), String> {
        let st = unsafe { (self.cuModuleUnload)(module) };
        self.check(st, "cuModuleUnload")
    }

    pub fn module_get_function(&self, module: CUmodule, name: &str) -> Result<CUfunction, String> {
        let cname = CString::new(name).map_err(|_| format!("Invalid kernel name: {}", name))?;
        let mut func: CUfunction = ptr::null_mut();
        let st = unsafe { (self.cuModuleGetFunction)(&mut func, module, cname.as_ptr()) };
        self.check(st, &format!("cuModuleGetFunction({})", name))?;
        Ok(func)
    }

    pub fn mem_alloc(&self, bytes: usize) -> Result<CUdeviceptr, String> {
        let mut dptr: CUdeviceptr = 0;
        let alloc_bytes = bytes.max(16);
        let st = unsafe { (self.cuMemAlloc_v2)(&mut dptr, alloc_bytes) };
        self.check(st, &format!("cuMemAlloc_v2({} bytes)", alloc_bytes))?;
        Ok(dptr)
    }

    pub fn mem_free(&self, dptr: CUdeviceptr) -> Result<(), String> {
        if dptr == 0 {
            return Ok(());
        }
        let st = unsafe { (self.cuMemFree_v2)(dptr) };
        self.check(st, "cuMemFree_v2")
    }

    pub fn mem_host_alloc_mapped(&self, bytes: usize) -> Result<(*mut c_void, CUdeviceptr), String> {
        let f_alloc = self
            .cuMemHostAlloc
            .ok_or("cuMemHostAlloc not available in nvcuda.dll")?;
        let f_get = self
            .cuMemHostGetDevicePointer_v2
            .ok_or("cuMemHostGetDevicePointer_v2 not available in nvcuda.dll")?;
        let mut hptr: *mut c_void = ptr::null_mut();
        let alloc_b = bytes.max(64);
        let st = unsafe { f_alloc(&mut hptr, alloc_b, CU_MEMHOSTALLOC_DEVICEMAP) };
        self.check(st, &format!("cuMemHostAlloc({} bytes)", alloc_b))?;
        let mut dptr: CUdeviceptr = 0;
        let st2 = unsafe { f_get(&mut dptr, hptr, 0) };
        self.check(st2, "cuMemHostGetDevicePointer_v2")?;
        Ok((hptr, dptr))
    }

    pub fn mem_free_host(&self, hptr: *mut c_void) -> Result<(), String> {
        if hptr.is_null() {
            return Ok(());
        }
        if let Some(f) = self.cuMemFreeHost {
            let st = unsafe { f(hptr) };
            self.check(st, "cuMemFreeHost")?;
        }
        Ok(())
    }

    pub fn mem_get_info(&self) -> Option<(usize, usize)> {
        let f = self.cuMemGetInfo_v2?;
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        let st = unsafe { f(&mut free_b, &mut total_b) };
        if st == CUDA_SUCCESS {
            Some((free_b, total_b))
        } else {
            None
        }
    }

    pub fn memcpy_htod(&self, dst: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        let st = unsafe { (self.cuMemcpyHtoD_v2)(dst, src.as_ptr() as *const c_void, src.len()) };
        self.check(st, "cuMemcpyHtoD_v2")
    }

    pub fn memcpy_dtoh(&self, dst: &mut [u8], src: CUdeviceptr) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let st = unsafe { (self.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, src, dst.len()) };
        self.check(st, "cuMemcpyDtoH_v2")
    }

    pub fn memcpy_dtod_async(
        &self,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        bytes: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let st = unsafe { (self.cuMemcpyDtoDAsync_v2)(dst, src, bytes, stream) };
        self.check(st, "cuMemcpyDtoDAsync_v2")
    }

    pub fn memcpy_htod_async(
        &self,
        dst: CUdeviceptr,
        src: &[u8],
        stream: CUstream,
    ) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            (self.cuMemcpyHtoDAsync_v2)(dst, src.as_ptr() as *const c_void, src.len(), stream)
        };
        self.check(st, "cuMemcpyHtoDAsync_v2")
    }

    pub fn memcpy_dtoh_async(
        &self,
        dst: &mut [u8],
        src: CUdeviceptr,
        stream: CUstream,
    ) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let st = unsafe {
            (self.cuMemcpyDtoHAsync_v2)(dst.as_mut_ptr() as *mut c_void, src, dst.len(), stream)
        };
        self.check(st, "cuMemcpyDtoHAsync_v2")
    }

    pub fn memset_d8(&self, dst: CUdeviceptr, val: u8, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let st = unsafe { (self.cuMemsetD8_v2)(dst, val, bytes) };
        self.check(st, "cuMemsetD8_v2")
    }

    pub fn memset_d32_async(
        &self,
        dst: CUdeviceptr,
        val: u32,
        count: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let st = unsafe { (self.cuMemsetD32Async)(dst, val, count, stream) };
        self.check(st, "cuMemsetD32Async")
    }

    pub fn stream_create(&self, flags: u32) -> Result<CUstream, String> {
        let mut s: CUstream = ptr::null_mut();
        let st = unsafe { (self.cuStreamCreate)(&mut s, flags) };
        self.check(st, "cuStreamCreate")?;
        Ok(s)
    }

    pub fn stream_destroy(&self, stream: CUstream) -> Result<(), String> {
        let st = unsafe { (self.cuStreamDestroy_v2)(stream) };
        self.check(st, "cuStreamDestroy_v2")
    }

    pub fn stream_synchronize(&self, stream: CUstream) -> Result<(), String> {
        let st = unsafe { (self.cuStreamSynchronize)(stream) };
        self.check(st, "cuStreamSynchronize")
    }

    pub fn pin_l2_window(&self, dptr: CUdeviceptr, num_bytes: usize, stream: CUstream) -> bool {
        let (Some(set_attr), true) = (self.cuStreamSetAttribute, dptr != 0 && num_bytes > 0) else {
            return false;
        };
        unsafe {
            if let Some(set_lim) = self.cuCtxSetLimit {
                let limit_bytes = num_bytes.min(3 * 1024 * 1024);
                let _ = set_lim(0x06, limit_bytes);
            }
            let win = CUaccessPolicyWindow {
                base_ptr: dptr as *mut c_void,
                num_bytes,
                hit_ratio: 1.0,
                hit_prop: 2,  // CU_ACCESS_PROPERTY_PERSISTING
                miss_prop: 1, // CU_ACCESS_PROPERTY_STREAMING
                _pad: [0u8; 32],
            };
            set_attr(stream, 1, &win as *const CUaccessPolicyWindow as *const c_void)
                == CUDA_SUCCESS
        }
    }

    #[inline]
    pub fn launch_kernel(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        stream: CUstream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let st = unsafe {
            (self.cuLaunchKernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        self.check(st, "cuLaunchKernel")
    }

    pub fn stream_begin_capture(&self, stream: CUstream, mode: i32) -> Result<(), String> {
        let st = unsafe { (self.cuStreamBeginCapture_v2)(stream, mode) };
        self.check(st, "cuStreamBeginCapture_v2")
    }

    pub fn stream_end_capture(&self, stream: CUstream) -> Result<CUgraph, String> {
        let mut graph: CUgraph = ptr::null_mut();
        let st = unsafe { (self.cuStreamEndCapture)(stream, &mut graph) };
        self.check(st, "cuStreamEndCapture")?;
        Ok(graph)
    }

    pub fn graph_instantiate(&self, graph: CUgraph) -> Result<CUgraphExec, String> {
        let mut exec: CUgraphExec = ptr::null_mut();
        let st = unsafe {
            if let Some(f) = self.cuGraphInstantiateWithFlags {
                f(&mut exec, graph, 0)
            } else if let Some(f) = self.cuGraphInstantiate_v2 {
                f(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0)
            } else {
                return Err("No graph instantiate function available".to_string());
            }
        };
        self.check(st, "cuGraphInstantiate")?;
        Ok(exec)
    }

    #[inline]
    pub fn graph_launch(&self, exec: CUgraphExec, stream: CUstream) -> Result<(), String> {
        let st = unsafe { (self.cuGraphLaunch)(exec, stream) };
        self.check(st, "cuGraphLaunch")
    }

    pub fn graph_exec_destroy(&self, exec: CUgraphExec) -> Result<(), String> {
        let st = unsafe { (self.cuGraphExecDestroy)(exec) };
        self.check(st, "cuGraphExecDestroy")
    }

    pub fn graph_destroy(&self, graph: CUgraph) -> Result<(), String> {
        let st = unsafe { (self.cuGraphDestroy)(graph) };
        self.check(st, "cuGraphDestroy")
    }

    pub fn event_create(&self) -> Result<CUevent, String> {
        let mut ev: CUevent = ptr::null_mut();
        let st = unsafe { (self.cuEventCreate)(&mut ev, CU_EVENT_DEFAULT) };
        self.check(st, "cuEventCreate")?;
        Ok(ev)
    }

    pub fn event_destroy(&self, ev: CUevent) -> Result<(), String> {
        let st = unsafe { (self.cuEventDestroy_v2)(ev) };
        self.check(st, "cuEventDestroy_v2")
    }

    pub fn event_record(&self, ev: CUevent, stream: CUstream) -> Result<(), String> {
        let st = unsafe { (self.cuEventRecord)(ev, stream) };
        self.check(st, "cuEventRecord")
    }

    pub fn event_synchronize(&self, ev: CUevent) -> Result<(), String> {
        let st = unsafe { (self.cuEventSynchronize)(ev) };
        self.check(st, "cuEventSynchronize")
    }

    pub fn event_elapsed_ms(&self, start: CUevent, end: CUevent) -> Result<f32, String> {
        let mut ms: f32 = 0.0;
        let st = unsafe { (self.cuEventElapsedTime)(&mut ms, start, end) };
        self.check(st, "cuEventElapsedTime")?;
        Ok(ms)
    }
}
