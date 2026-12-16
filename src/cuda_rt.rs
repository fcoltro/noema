use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;

const CUDA_SUCCESS: CuResult = 0;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;

const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

#[cfg(windows)]
mod dynlib {
    use std::ffi::{CString, c_char, c_void};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    pub struct Lib(*mut c_void);
    unsafe impl Send for Lib {}
    unsafe impl Sync for Lib {}

    impl Lib {
        pub fn open_cuda() -> Option<Self> {
            let name = CString::new("nvcuda.dll").ok()?;
            let h = unsafe { LoadLibraryA(name.as_ptr()) };
            if h.is_null() { None } else { Some(Self(h)) }
        }
        pub unsafe fn sym(&self, name: &str) -> Option<*mut c_void> {
            let c = CString::new(name).ok()?;
            let p = unsafe { GetProcAddress(self.0, c.as_ptr()) };
            if p.is_null() { None } else { Some(p) }
        }
    }
    impl Drop for Lib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    FreeLibrary(self.0);
                }
            }
        }
    }
}

#[cfg(unix)]
mod dynlib {
    use std::ffi::{CString, c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub struct Lib(*mut c_void);
    unsafe impl Send for Lib {}
    unsafe impl Sync for Lib {}

    impl Lib {
        pub fn open_cuda() -> Option<Self> {
            for candidate in ["libcuda.so.1", "libcuda.so"] {
                if let Ok(name) = CString::new(candidate) {
                    let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
                    if !h.is_null() {
                        return Some(Self(h));
                    }
                }
            }
            None
        }
        pub unsafe fn sym(&self, name: &str) -> Option<*mut c_void> {
            let c = CString::new(name).ok()?;
            let p = unsafe { dlsym(self.0, c.as_ptr()) };
            if p.is_null() { None } else { Some(p) }
        }
    }
    impl Drop for Lib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    dlclose(self.0);
                }
            }
        }
    }
}

type FnCuInit = unsafe extern "system" fn(c_uint) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> CuResult;
type FnCuDeviceGet = unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult;
type FnCuCtxCreate = unsafe extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type FnCuCtxDestroy = unsafe extern "system" fn(CuContext) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "system" fn(CuContext) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;
type FnCuMemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult;
type FnCuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "system" fn(
    *mut CuModule,
    *const c_void,
    c_uint,
    *mut c_int,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleUnload = unsafe extern "system" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuMemAlloc = unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "system" fn(CuDevicePtr) -> CuResult;
type FnCuMemcpyHtoD = unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuStreamCreate = unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamDestroy = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuEventCreate = unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventDestroy = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "system" fn(CuEvent, CuStream) -> CuResult;
type FnCuEventSynchronize = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuEventElapsedTime = unsafe extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult;
type FnCuLaunchKernel = unsafe extern "system" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;

#[derive(Clone, Debug)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub total_vram_mb: usize,
}

impl GpuDeviceInfo {
    pub fn sm_target(&self) -> String {
        // Use sm_80 or exact sm_XY supported by driver PTX JIT (sm_89 on RTX 40xx).
        format!("sm_{}{}", self.sm_major, self.sm_minor)
    }
}

/// Zero-dependency dynamically loaded NVIDIA CUDA Driver Runtime (`nvcuda.dll` / `libcuda.so.1`).
/// Compiles NOEMA PTX directly into native GPU SASS machine code without needing the CUDA SDK!
pub struct CudaRuntime {
    _lib: dynlib::Lib,
    ctx: CuContext,
    pub info: GpuDeviceInfo,
    cu_ctx_destroy: FnCuCtxDestroy,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_sync: FnCuCtxSynchronize,
    cu_host_alloc: FnCuMemHostAlloc,
    cu_host_free: FnCuMemFreeHost,
    cu_mod_load_ex: FnCuModuleLoadDataEx,
    cu_mod_unload: FnCuModuleUnload,
    cu_mod_get_fn: FnCuModuleGetFunction,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_htod: FnCuMemcpyHtoD,
    cu_dtoh: FnCuMemcpyDtoH,
    cu_htod_async: FnCuMemcpyHtoDAsync,
    cu_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_sync: FnCuStreamSynchronize,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_event_sync: FnCuEventSynchronize,
    cu_event_elapsed: FnCuEventElapsedTime,
    cu_launch: FnCuLaunchKernel,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

macro_rules! load_fn {
    ($lib:expr, $name:expr, $ty:ty) => {{
        let p = unsafe { $lib.sym($name) }.ok_or_else(|| format!("missing CUDA symbol {}", $name))?;
        unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
    }};
}

impl CudaRuntime {
    /// Attempt to initialize the NVIDIA CUDA Driver API on device 0.
    /// Returns `Err(...)` cleanly on systems without an NVIDIA GPU.
    pub fn try_init() -> Result<Self, String> {
        let lib = dynlib::Lib::open_cuda().ok_or("nvcuda.dll / libcuda.so not found")?;

        let cu_init = load_fn!(lib, "cuInit", FnCuInit);
        let cu_dev_count = load_fn!(lib, "cuDeviceGetCount", FnCuDeviceGetCount);
        let cu_dev_get = load_fn!(lib, "cuDeviceGet", FnCuDeviceGet);
        let cu_dev_name = load_fn!(lib, "cuDeviceGetName", FnCuDeviceGetName);
        let cu_dev_attr = load_fn!(lib, "cuDeviceGetAttribute", FnCuDeviceGetAttribute);
        let cu_dev_mem = load_fn!(lib, "cuDeviceTotalMem_v2", FnCuDeviceTotalMem);
        let cu_ctx_create = load_fn!(lib, "cuCtxCreate_v2", FnCuCtxCreate);

        let cu_ctx_destroy = load_fn!(lib, "cuCtxDestroy_v2", FnCuCtxDestroy);
        let cu_ctx_set_current = load_fn!(lib, "cuCtxSetCurrent", FnCuCtxSetCurrent);
        let cu_ctx_sync = load_fn!(lib, "cuCtxSynchronize", FnCuCtxSynchronize);
        let cu_host_alloc = load_fn!(lib, "cuMemHostAlloc", FnCuMemHostAlloc);
        let cu_host_free = load_fn!(lib, "cuMemFreeHost", FnCuMemFreeHost);
        let cu_mod_load_ex = load_fn!(lib, "cuModuleLoadDataEx", FnCuModuleLoadDataEx);
        let cu_mod_unload = load_fn!(lib, "cuModuleUnload", FnCuModuleUnload);
        let cu_mod_get_fn = load_fn!(lib, "cuModuleGetFunction", FnCuModuleGetFunction);
        let cu_mem_alloc = load_fn!(lib, "cuMemAlloc_v2", FnCuMemAlloc);
        let cu_mem_free = load_fn!(lib, "cuMemFree_v2", FnCuMemFree);
        let cu_htod = load_fn!(lib, "cuMemcpyHtoD_v2", FnCuMemcpyHtoD);
        let cu_dtoh = load_fn!(lib, "cuMemcpyDtoH_v2", FnCuMemcpyDtoH);
        let cu_htod_async = load_fn!(lib, "cuMemcpyHtoDAsync_v2", FnCuMemcpyHtoDAsync);
        let cu_dtoh_async = load_fn!(lib, "cuMemcpyDtoHAsync_v2", FnCuMemcpyDtoHAsync);
        let cu_stream_create = load_fn!(lib, "cuStreamCreate", FnCuStreamCreate);
        let cu_stream_destroy = load_fn!(lib, "cuStreamDestroy_v2", FnCuStreamDestroy);
        let cu_stream_sync = load_fn!(lib, "cuStreamSynchronize", FnCuStreamSynchronize);
        let cu_event_create = load_fn!(lib, "cuEventCreate", FnCuEventCreate);
        let cu_event_destroy = load_fn!(lib, "cuEventDestroy_v2", FnCuEventDestroy);
        let cu_event_record = load_fn!(lib, "cuEventRecord", FnCuEventRecord);
        let cu_event_sync = load_fn!(lib, "cuEventSynchronize", FnCuEventSynchronize);
        let cu_event_elapsed = load_fn!(lib, "cuEventElapsedTime", FnCuEventElapsedTime);
        let cu_launch = load_fn!(lib, "cuLaunchKernel", FnCuLaunchKernel);

        unsafe {
            let r = cu_init(0);
            if r != CUDA_SUCCESS {
                return Err(format!("cuInit failed with code {r}"));
            }
            let mut count: c_int = 0;
            if cu_dev_count(&mut count) != CUDA_SUCCESS || count <= 0 {
                return Err("no CUDA GPUs detected".into());
            }
            let mut dev: CuDevice = 0;
            if cu_dev_get(&mut dev, 0) != CUDA_SUCCESS {
                return Err("cuDeviceGet(0) failed".into());
            }
            let mut name_buf = [0u8; 256];
            let _ = cu_dev_name(name_buf.as_mut_ptr() as *mut c_char, 256, dev);
            let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .trim()
                .to_string();

            let mut sm_major = 8;
            let mut sm_minor = 0;
            let mut sm_count = 1;
            let _ = cu_dev_attr(&mut sm_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
            let _ = cu_dev_attr(&mut sm_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
            let _ = cu_dev_attr(&mut sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
            let mut total_bytes: usize = 0;
            let _ = cu_dev_mem(&mut total_bytes, dev);

            let mut ctx: CuContext = ptr::null_mut();
            let rc = cu_ctx_create(&mut ctx, 0, dev);
            if rc != CUDA_SUCCESS {
                return Err(format!("cuCtxCreate_v2 failed with code {rc}"));
            }

            Ok(Self {
                _lib: lib,
                ctx,
                info: GpuDeviceInfo {
                    name,
                    sm_major,
                    sm_minor,
                    sm_count,
                    total_vram_mb: total_bytes / (1024 * 1024),
                },
                cu_ctx_destroy,
                cu_ctx_set_current,
                cu_ctx_sync,
                cu_host_alloc,
                cu_host_free,
                cu_mod_load_ex,
                cu_mod_unload,
                cu_mod_get_fn,
                cu_mem_alloc,
                cu_mem_free,
                cu_htod,
                cu_dtoh,
                cu_htod_async,
                cu_dtoh_async,
                cu_stream_create,
                cu_stream_destroy,
                cu_stream_sync,
                cu_event_create,
                cu_event_destroy,
                cu_event_record,
                cu_event_sync,
                cu_event_elapsed,
                cu_launch,
            })
        }
    }

    /// JIT-compile raw PTX assembly inside the NVIDIA driver into native GPU SASS machine code!
    pub fn load_ptx(&self, ptx: &str, entry_name: &str) -> Result<CudaKernel<'_>, String> {
        let ptx_c = CString::new(ptx).map_err(|_| "PTX contained interior NUL byte")?;
        let entry_c = CString::new(entry_name).map_err(|_| "invalid kernel name")?;

        let mut err_buf = vec![0u8; 4096];
        let mut info_buf = vec![0u8; 1024];
        let mut options = [
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut opt_vals: [*mut c_void; 4] = [
            err_buf.as_mut_ptr() as *mut c_void,
            err_buf.len() as *mut c_void,
            info_buf.as_mut_ptr() as *mut c_void,
            info_buf.len() as *mut c_void,
        ];

        let mut module: CuModule = ptr::null_mut();
        let rc = unsafe {
            (self.cu_mod_load_ex)(
                &mut module,
                ptx_c.as_ptr() as *const c_void,
                options.len() as c_uint,
                options.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let err_msg = unsafe {
                CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .to_string()
            };
            return Err(format!("PTX JIT failed (code {rc}): {err_msg}"));
        }
        let mut func: CuFunction = ptr::null_mut();
        let rf = unsafe { (self.cu_mod_get_fn)(&mut func, module, entry_c.as_ptr()) };
        if rf != CUDA_SUCCESS {
            unsafe {
                (self.cu_mod_unload)(module);
            }
            return Err(format!("cuModuleGetFunction({entry_name}) failed: {rf}"));
        }
        Ok(CudaKernel {
            rt: self,
            module,
            func,
            ptx_bytes: ptx.len(),
        })
    }

    pub fn bind_thread(&self) -> Result<(), String> {
        let rc = unsafe { (self.cu_ctx_set_current)(self.ctx) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuCtxSetCurrent failed: {rc}"));
        }
        Ok(())
    }

    /// Allocate page-locked (pinned) host memory for full-speed async PCIe DMA overlap!
    pub fn alloc_pinned<T: Copy + Default>(&self, len: usize) -> Result<PinnedHostBuf<'_, T>, String> {
        let bytes = (len * std::mem::size_of::<T>()).max(16);
        let mut ptr: *mut c_void = ptr::null_mut();
        // CU_MEMHOSTALLOC_PORTABLE = 0x01
        let rc = unsafe { (self.cu_host_alloc)(&mut ptr, bytes, 1) };
        if rc != CUDA_SUCCESS || ptr.is_null() {
            return Err(format!("cuMemHostAlloc({bytes}) failed: {rc}"));
        }
        unsafe {
            ptr::write_bytes(ptr as *mut u8, 0, bytes);
        }
        Ok(PinnedHostBuf {
            rt: self,
            ptr: ptr as *mut T,
            len,
        })
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<CudaBuffer<'_>, String> {
        let mut dptr: CuDevicePtr = 0;
        let rc = unsafe { (self.cu_mem_alloc)(&mut dptr, bytes.max(16)) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemAlloc({bytes}) failed: {rc}"));
        }
        Ok(CudaBuffer {
            rt: self,
            ptr: dptr,
            bytes,
        })
    }

    pub fn copy_htod<T>(&self, dst: &CudaBuffer<'_>, src: &[T]) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(src);
        let rc = unsafe { (self.cu_htod)(dst.ptr, src.as_ptr() as *const c_void, nbytes) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemcpyHtoD failed: {rc}"));
        }
        Ok(())
    }

    pub fn copy_dtoh<T>(&self, dst: &mut [T], src: &CudaBuffer<'_>) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(dst);
        let rc = unsafe { (self.cu_dtoh)(dst.as_mut_ptr() as *mut c_void, src.ptr, nbytes) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemcpyDtoH failed: {rc}"));
        }
        Ok(())
    }

    pub fn copy_htod_async<T>(&self, dst: &CudaBuffer<'_>, src: &[T], stream: CuStream) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(src);
        let rc = unsafe { (self.cu_htod_async)(dst.ptr, src.as_ptr() as *const c_void, nbytes, stream) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemcpyHtoDAsync failed: {rc}"));
        }
        Ok(())
    }

    pub fn copy_dtoh_async<T>(&self, dst: &mut [T], src: &CudaBuffer<'_>, stream: CuStream) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(dst);
        let rc = unsafe { (self.cu_dtoh_async)(dst.as_mut_ptr() as *mut c_void, src.ptr, nbytes, stream) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuMemcpyDtoHAsync failed: {rc}"));
        }
        Ok(())
    }

    pub fn create_stream(&self) -> Result<CudaStream<'_>, String> {
        let mut s: CuStream = ptr::null_mut();
        let rc = unsafe { (self.cu_stream_create)(&mut s, 0) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuStreamCreate failed: {rc}"));
        }
        Ok(CudaStream { rt: self, raw: s })
    }

    pub fn sync(&self) -> Result<(), String> {
        let rc = unsafe { (self.cu_ctx_sync)() };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuCtxSynchronize failed: {rc}"));
        }
        Ok(())
    }

    /// Time a GPU closure directly on GPU hardware using CUDA Events (returns milliseconds!).
    pub fn time_gpu_ms(&self, mut f: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
        let mut ev0: CuEvent = ptr::null_mut();
        let mut ev1: CuEvent = ptr::null_mut();
        unsafe {
            if (self.cu_event_create)(&mut ev0, 0) != CUDA_SUCCESS
                || (self.cu_event_create)(&mut ev1, 0) != CUDA_SUCCESS
            {
                return Err("cuEventCreate failed".into());
            }
            (self.cu_event_record)(ev0, ptr::null_mut());
        }
        f()?;
        let mut ms = 0.0f32;
        unsafe {
            (self.cu_event_record)(ev1, ptr::null_mut());
            (self.cu_event_sync)(ev1);
            (self.cu_event_elapsed)(&mut ms, ev0, ev1);
            (self.cu_event_destroy)(ev0);
            (self.cu_event_destroy)(ev1);
        }
        Ok(ms as f64)
    }
}

impl Drop for CudaRuntime {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                (self.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

pub struct PinnedHostBuf<'a, T> {
    rt: &'a CudaRuntime,
    ptr: *mut T,
    len: usize,
}

impl<T> PinnedHostBuf<'_, T> {
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T> Drop for PinnedHostBuf<'_, T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.rt.cu_host_free)(self.ptr as *mut c_void);
            }
        }
    }
}

pub struct CudaBuffer<'a> {
    rt: &'a CudaRuntime,
    pub ptr: CuDevicePtr,
    pub bytes: usize,
}

impl Drop for CudaBuffer<'_> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                (self.rt.cu_mem_free)(self.ptr);
            }
        }
    }
}

pub struct CudaStream<'a> {
    rt: &'a CudaRuntime,
    pub raw: CuStream,
}

impl CudaStream<'_> {
    pub fn sync(&self) -> Result<(), String> {
        let rc = unsafe { (self.rt.cu_stream_sync)(self.raw) };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuStreamSynchronize failed: {rc}"));
        }
        Ok(())
    }
}

impl Drop for CudaStream<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (self.rt.cu_stream_destroy)(self.raw);
            }
        }
    }
}

pub struct CudaKernel<'a> {
    rt: &'a CudaRuntime,
    module: CuModule,
    func: CuFunction,
    pub ptx_bytes: usize,
}

unsafe impl Send for CudaKernel<'_> {}
unsafe impl Sync for CudaKernel<'_> {}

impl CudaKernel<'_> {
    pub fn launch(
        &self,
        grid_x: u32,
        block_x: u32,
        stream: CuStream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.rt.cu_launch)(
                self.func,
                grid_x,
                1,
                1,
                block_x,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(format!("cuLaunchKernel failed: {rc}"));
        }
        Ok(())
    }
}

impl Drop for CudaKernel<'_> {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                (self.rt.cu_mod_unload)(self.module);
            }
        }
    }
}
