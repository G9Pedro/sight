//! Zero-dependency cross-vendor GPU compute runtime (OpenCL C-API dynamic FFI).
//!
//! Dynamically loads `OpenCL.dll` (Windows), `libOpenCL.so.1` / `libOpenCL.so` (Linux),
//! or `OpenCL.framework/OpenCL` (macOS) at runtime with zero Cargo dependencies and zero
//! compile-time SDK requirement. Falls back transparently to CPU if no GPU is available
//! or when `SIGHT_DEVICE=cpu` is set.

pub type PlaneCostMap = (Vec<[f32; 4]>, Vec<f32>);

use crate::json::{json, Value};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

type ClInt = i32;
type ClUint = u32;
type ClBitfield = u64;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClCommandQueue = *mut c_void;
type ClMem = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;

const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_GPU: ClBitfield = 1 << 2;
const CL_DEVICE_TYPE_ALL: ClBitfield = 0xFFFF_FFFF;

const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_DEVICE_VENDOR: ClUint = 0x102C;
const CL_DRIVER_VERSION: ClUint = 0x102D;
const CL_DEVICE_VERSION: ClUint = 0x102F;
const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
const CL_DEVICE_MAX_CLOCK_FREQUENCY: ClUint = 0x100C;
const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
const CL_DEVICE_MAX_WORK_GROUP_SIZE: ClUint = 0x1004;

const CL_MEM_READ_WRITE: ClBitfield = 1 << 0;
const CL_MEM_WRITE_ONLY: ClBitfield = 1 << 1;
const CL_MEM_READ_ONLY: ClBitfield = 1 << 2;
const CL_MEM_COPY_HOST_PTR: ClBitfield = 1 << 5;

const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;
const CL_TRUE: ClUint = 1;

#[cfg(windows)]
mod dynlib {
    use std::ffi::{c_char, c_void};
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub unsafe fn open(candidates: &[&str]) -> Option<*mut c_void> {
        for c in candidates {
            if let Ok(cs) = std::ffi::CString::new(*c) {
                let h = LoadLibraryA(cs.as_ptr());
                if !h.is_null() {
                    return Some(h);
                }
            }
        }
        None
    }
    pub unsafe fn sym(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let cs = std::ffi::CString::new(name).ok()?;
        let p = GetProcAddress(handle, cs.as_ptr());
        (!p.is_null()).then_some(p)
    }
}

#[cfg(unix)]
mod dynlib {
    use std::ffi::{c_char, c_int, c_void};
    const RTLD_LAZY: c_int = 1;
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    pub unsafe fn open(candidates: &[&str]) -> Option<*mut c_void> {
        for c in candidates {
            if let Ok(cs) = std::ffi::CString::new(*c) {
                let h = dlopen(cs.as_ptr(), RTLD_LAZY);
                if !h.is_null() {
                    return Some(h);
                }
            }
        }
        None
    }
    pub unsafe fn sym(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let cs = std::ffi::CString::new(name).ok()?;
        let p = dlsym(handle, cs.as_ptr());
        (!p.is_null()).then_some(p)
    }
}

// One declaration supplies the ABI, symbol name and destination pointer type.
macro_rules! opencl_api {
    ($($name:ident: $signature:ty),+ $(,)?) => {
        #[allow(non_snake_case)]
        struct ClApi { $($name: $signature),+ }
        impl ClApi {
            fn bind(handle: *mut c_void) -> crate::error::Result<Self> {
                Ok(Self {
                    $($name: {
                        let symbol = unsafe { dynlib::sym(handle, stringify!($name)) }
                            .ok_or_else(|| format!("OpenCL symbol missing: {}", stringify!($name)))?;
                        // SAFETY: The field names and system ABI signatures below follow OpenCL 1.2.
                        unsafe { std::mem::transmute::<*mut c_void, $signature>(symbol) }
                    }),+
                })
            }
        }
    };
}

opencl_api! {
    clGetPlatformIDs: unsafe extern "system" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt,
    clGetDeviceIDs:
        unsafe extern "system" fn(ClPlatformId, ClBitfield, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt,
    clGetDeviceInfo: unsafe extern "system" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clCreateContext: unsafe extern "system" fn(
        *const isize,
        ClUint,
        *const ClDeviceId,
        *const c_void,
        *mut c_void,
        *mut ClInt,
    ) -> ClContext,
    clCreateCommandQueue:
        unsafe extern "system" fn(ClContext, ClDeviceId, ClBitfield, *mut ClInt) -> ClCommandQueue,
    clCreateBuffer: unsafe extern "system" fn(ClContext, ClBitfield, usize, *mut c_void, *mut ClInt) -> ClMem,
    clReleaseMemObject: unsafe extern "system" fn(ClMem) -> ClInt,
    clEnqueueWriteBuffer: unsafe extern "system" fn(
        ClCommandQueue,
        ClMem,
        ClUint,
        usize,
        usize,
        *const c_void,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clEnqueueReadBuffer: unsafe extern "system" fn(
        ClCommandQueue,
        ClMem,
        ClUint,
        usize,
        usize,
        *mut c_void,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clCreateProgramWithSource: unsafe extern "system" fn(
        ClContext,
        ClUint,
        *const *const c_char,
        *const usize,
        *mut ClInt,
    ) -> ClProgram,
    clBuildProgram: unsafe extern "system" fn(
        ClProgram,
        ClUint,
        *const ClDeviceId,
        *const c_char,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clGetProgramBuildInfo:
        unsafe extern "system" fn(ClProgram, ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clCreateKernel: unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    clReleaseKernel: unsafe extern "system" fn(ClKernel) -> ClInt,
    clSetKernelArg: unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    clEnqueueNDRangeKernel: unsafe extern "system" fn(
        ClCommandQueue,
        ClKernel,
        ClUint,
        *const usize,
        *const usize,
        *const usize,
        ClUint,
        *const c_void,
        *mut c_void,
    ) -> ClInt,
    clFinish: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
}

impl ClApi {
    fn load() -> crate::error::Result<Self> {
        #[cfg(windows)]
        let candidates = &["OpenCL.dll"];
        #[cfg(target_os = "macos")]
        let candidates = &["/System/Library/Frameworks/OpenCL.framework/OpenCL"];
        #[cfg(all(unix, not(target_os = "macos")))]
        let candidates = &["libOpenCL.so.1", "libOpenCL.so"];

        let h = unsafe { dynlib::open(candidates) }.ok_or("OpenCL runtime library not found")?;
        Self::bind(h)
    }

    fn device_str(&self, dev: ClDeviceId, param: ClUint) -> String {
        let mut sz = 0usize;
        unsafe { (self.clGetDeviceInfo)(dev, param, 0, ptr::null_mut(), &mut sz) };
        if sz == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; sz];
        unsafe { (self.clGetDeviceInfo)(dev, param, sz, buf.as_mut_ptr() as *mut c_void, ptr::null_mut()) };
        CStr::from_bytes_until_nul(&buf)
            .map(|c| c.to_string_lossy().trim().to_string())
            .unwrap_or_else(|_| String::from_utf8_lossy(&buf).trim().to_string())
    }

    fn device_u32(&self, dev: ClDeviceId, param: ClUint) -> u32 {
        let mut v = 0u32;
        unsafe { (self.clGetDeviceInfo)(dev, param, 4, &mut v as *mut u32 as *mut c_void, ptr::null_mut()) };
        v
    }

    fn device_u64(&self, dev: ClDeviceId, param: ClUint) -> u64 {
        let mut v = 0u64;
        unsafe { (self.clGetDeviceInfo)(dev, param, 8, &mut v as *mut u64 as *mut c_void, ptr::null_mut()) };
        v
    }

    fn device_usize(&self, dev: ClDeviceId, param: ClUint) -> usize {
        let mut v = 0usize;
        unsafe {
            (self.clGetDeviceInfo)(
                dev,
                param,
                std::mem::size_of::<usize>(),
                &mut v as *mut usize as *mut c_void,
                ptr::null_mut(),
            )
        };
        v
    }
}

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: String,
    pub driver: String,
    pub opencl_version: String,
    pub compute_units: u32,
    pub max_clock_mhz: u32,
    pub vram_mb: u64,
    pub max_work_group: usize,
    pub compile_ms: f64,
}

impl GpuInfo {
    pub fn to_json(&self) -> Value {
        json!({
            "available": true,
            "backend": "opencl-native-ffi",
            "name": self.name,
            "vendor": self.vendor,
            "driver": self.driver,
            "openclVersion": self.opencl_version,
            "computeUnits": self.compute_units,
            "maxClockMhz": self.max_clock_mhz,
            "vramMb": self.vram_mb,
            "maxWorkGroup": self.max_work_group,
            "kernelCompileMs": (self.compile_ms * 100.0).round() / 100.0,
        })
    }
}

// =============================================================================
// Embedded Pure OpenCL C GPU Compute Kernels (JIT compiled to native GPU ISA)
// =============================================================================
const KERNELS_SRC: &str = include_str!("gpu/kernels.cl");

pub struct GpuContext {
    api: ClApi,
    context: ClContext,
    queue: ClCommandQueue,
    program: ClProgram,
    pub info: GpuInfo,
    lock: Mutex<()>,
}

// SAFETY: OpenCL contexts and command queues are synchronized via `self.lock`.
unsafe impl Send for GpuContext {}
unsafe impl Sync for GpuContext {}

struct Kernel {
    raw: ClKernel,
    release: unsafe extern "system" fn(ClKernel) -> ClInt,
}
impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: Each successful clCreateKernel has one non-clonable owner.
        unsafe { (self.release)(self.raw) };
    }
}

mod sealed {
    pub trait Scalar {}
    impl Scalar for f32 {}
    impl Scalar for i32 {}
    impl Scalar for u32 {}
    impl Scalar for u8 {}
    impl<T: Scalar, const N: usize> Scalar for [T; N] {}
}
/// Device transfers require a padding-free representation with every bit pattern valid.
pub trait DeviceValue: sealed::Scalar + Copy {}
impl<T: sealed::Scalar + Copy> DeviceValue for T {}

pub struct GpuBuffer {
    mem: ClMem,
    api_release: unsafe extern "system" fn(ClMem) -> ClInt,
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if !self.mem.is_null() {
            unsafe { (self.api_release)(self.mem) };
        }
    }
}

pub fn device_preference() -> String {
    std::env::var("SIGHT_DEVICE").unwrap_or_else(|_| "auto".into()).to_lowercase()
}

pub fn set_device_preference(mode: &str) -> crate::error::Result<()> {
    match mode.to_lowercase().as_str() {
        "auto" | "gpu" | "cpu" => {
            std::env::set_var("SIGHT_DEVICE", mode.to_lowercase());
            Ok(())
        }
        _ => Err(crate::Error::Backend(format!("--device \"{mode}\": use auto, gpu, or cpu"))),
    }
}

pub fn gpu_enabled() -> bool {
    device_preference() != "cpu"
}

impl GpuContext {
    pub fn global() -> Option<&'static GpuContext> {
        if !gpu_enabled() {
            return None;
        }
        static CTX: OnceLock<crate::error::Result<GpuContext>> = OnceLock::new();
        CTX.get_or_init(Self::init).as_ref().ok()
    }

    pub fn probe_status() -> Value {
        if device_preference() == "cpu" {
            return json!({ "available": false, "disabledBy": "SIGHT_DEVICE=cpu" });
        }
        match Self::global() {
            Some(ctx) => ctx.info.to_json(),
            None => {
                let err = Self::init().err().unwrap_or_else(|| "no OpenCL GPU detected".into());
                json!({ "available": false, "reason": err })
            }
        }
    }

    fn init() -> crate::error::Result<Self> {
        let t0 = Instant::now();
        let api = ClApi::load()?;
        let mut n_plat = 0 as ClUint;
        let rc = unsafe { (api.clGetPlatformIDs)(0, ptr::null_mut(), &mut n_plat) };
        if rc != CL_SUCCESS || n_plat == 0 {
            return Err(crate::Error::Backend("no OpenCL platforms found".into()));
        }
        let mut plats = vec![ptr::null_mut(); n_plat as usize];
        unsafe { (api.clGetPlatformIDs)(n_plat, plats.as_mut_ptr(), ptr::null_mut()) };

        // Pick best GPU (highest compute_units * vram)
        let mut best: Option<(u64, ClDeviceId)> = None;
        for &plat in &plats {
            let mut n_dev = 0 as ClUint;
            let rc =
                unsafe { (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut n_dev) };
            if rc != CL_SUCCESS || n_dev == 0 {
                continue;
            }
            let mut devs = vec![ptr::null_mut(); n_dev as usize];
            unsafe {
                (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, n_dev, devs.as_mut_ptr(), ptr::null_mut())
            };
            for dev in devs {
                let cu = api.device_u32(dev, CL_DEVICE_MAX_COMPUTE_UNITS) as u64;
                let mem = api.device_u64(dev, CL_DEVICE_GLOBAL_MEM_SIZE) / (1024 * 1024);
                let score = cu.max(1) * mem.max(1);
                if best.is_none_or(|b| score > b.0) {
                    best = Some((score, dev));
                }
            }
        }
        let Some((_, dev)) = best else {
            // Check if any OpenCL device exists at all for diagnostics
            let _ = CL_DEVICE_TYPE_ALL;
            return Err(crate::Error::Backend("no OpenCL GPU device found".into()));
        };

        let mut err = 0 as ClInt;
        let context =
            unsafe { (api.clCreateContext)(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err) };
        if err != CL_SUCCESS || context.is_null() {
            return Err(crate::Error::Backend(format!("clCreateContext failed ({err})")));
        }
        let queue = unsafe { (api.clCreateCommandQueue)(context, dev, 0, &mut err) };
        if err != CL_SUCCESS || queue.is_null() {
            return Err(crate::Error::Backend(format!("clCreateCommandQueue failed ({err})")));
        }

        let src_c = CString::new(KERNELS_SRC).map_err(|e| e.to_string())?;
        let src_ptr = src_c.as_ptr();
        let src_len = KERNELS_SRC.len();
        let program = unsafe { (api.clCreateProgramWithSource)(context, 1, &src_ptr, &src_len, &mut err) };
        if err != CL_SUCCESS || program.is_null() {
            return Err(crate::Error::Backend(format!("clCreateProgramWithSource failed ({err})")));
        }
        let opts = c"-cl-fast-relaxed-math -cl-mad-enable";
        let build_rc =
            unsafe { (api.clBuildProgram)(program, 1, &dev, opts.as_ptr(), ptr::null(), ptr::null_mut()) };
        if build_rc != CL_SUCCESS {
            let mut log_sz = 0usize;
            unsafe {
                (api.clGetProgramBuildInfo)(
                    program,
                    dev,
                    CL_PROGRAM_BUILD_LOG,
                    0,
                    ptr::null_mut(),
                    &mut log_sz,
                )
            };
            let mut log_buf = vec![0u8; log_sz.max(1)];
            unsafe {
                (api.clGetProgramBuildInfo)(
                    program,
                    dev,
                    CL_PROGRAM_BUILD_LOG,
                    log_buf.len(),
                    log_buf.as_mut_ptr() as *mut c_void,
                    ptr::null_mut(),
                )
            };
            let log = String::from_utf8_lossy(&log_buf);
            return Err(crate::Error::Backend(format!("OpenCL kernel build failed ({build_rc}): {log}")));
        }

        let info = GpuInfo {
            name: api.device_str(dev, CL_DEVICE_NAME),
            vendor: api.device_str(dev, CL_DEVICE_VENDOR),
            driver: api.device_str(dev, CL_DRIVER_VERSION),
            opencl_version: api.device_str(dev, CL_DEVICE_VERSION),
            compute_units: api.device_u32(dev, CL_DEVICE_MAX_COMPUTE_UNITS),
            max_clock_mhz: api.device_u32(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY),
            vram_mb: api.device_u64(dev, CL_DEVICE_GLOBAL_MEM_SIZE) / (1024 * 1024),
            max_work_group: api.device_usize(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE),
            compile_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };

        Ok(Self { api, context, queue, program, info, lock: Mutex::new(()) })
    }

    pub fn alloc_copy<T: DeviceValue>(
        &self,
        data: &[T],
        flags: ClBitfield,
    ) -> crate::error::Result<GpuBuffer> {
        let bytes = std::mem::size_of_val(data);
        if bytes == 0 {
            return self.alloc_empty(4, flags);
        }
        let mut err = 0 as ClInt;
        let ptr_in = data.as_ptr() as *mut c_void;
        let use_flags = flags | CL_MEM_COPY_HOST_PTR;
        let mem = unsafe { (self.api.clCreateBuffer)(self.context, use_flags, bytes, ptr_in, &mut err) };
        if err != CL_SUCCESS || mem.is_null() {
            return Err(crate::Error::Backend(format!("clCreateBuffer({bytes}B) failed ({err})")));
        }
        Ok(GpuBuffer { mem, api_release: self.api.clReleaseMemObject })
    }

    pub fn alloc_empty(&self, bytes: usize, flags: ClBitfield) -> crate::error::Result<GpuBuffer> {
        let mut err = 0 as ClInt;
        let mem = unsafe {
            (self.api.clCreateBuffer)(self.context, flags, bytes.max(4), ptr::null_mut(), &mut err)
        };
        if err != CL_SUCCESS || mem.is_null() {
            return Err(crate::Error::Backend(format!("clCreateBuffer({bytes}B) failed ({err})")));
        }
        Ok(GpuBuffer { mem, api_release: self.api.clReleaseMemObject })
    }

    pub fn write_buf<T: DeviceValue>(&self, buf: &GpuBuffer, data: &[T]) -> crate::error::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(data);
        let rc = unsafe {
            (self.api.clEnqueueWriteBuffer)(
                self.queue,
                buf.mem,
                CL_TRUE,
                0,
                bytes,
                data.as_ptr() as *const c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clEnqueueWriteBuffer failed ({rc})")));
        }
        Ok(())
    }

    /// Compatibility shim. A borrowed slice cannot outlive an in-flight device write.
    #[deprecated(note = "use read_buf; borrowed destinations now wait for completion")]
    pub fn read_buf_async<T: DeviceValue>(&self, buf: &GpuBuffer, out: &mut [T]) -> crate::error::Result<()> {
        self.read_buf(buf, out)
    }

    pub fn read_buf<T: DeviceValue>(&self, buf: &GpuBuffer, out: &mut [T]) -> crate::error::Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let bytes = std::mem::size_of_val(out);
        let rc = unsafe {
            (self.api.clEnqueueReadBuffer)(
                self.queue,
                buf.mem,
                CL_TRUE,
                0,
                bytes,
                out.as_mut_ptr() as *mut c_void,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clEnqueueReadBuffer failed ({rc})")));
        }
        Ok(())
    }

    fn create_kernel(&self, name: &str) -> crate::error::Result<Kernel> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut err = 0 as ClInt;
        let k = unsafe { (self.api.clCreateKernel)(self.program, cname.as_ptr(), &mut err) };
        if err != CL_SUCCESS || k.is_null() {
            return Err(crate::Error::Backend(format!("clCreateKernel({name}) failed ({err})")));
        }
        Ok(Kernel { raw: k, release: self.api.clReleaseKernel })
    }

    fn set_arg_buf(&self, k: &Kernel, idx: u32, buf: &GpuBuffer) -> crate::error::Result<()> {
        let rc = unsafe {
            (self.api.clSetKernelArg)(
                k.raw,
                idx,
                std::mem::size_of::<ClMem>(),
                &buf.mem as *const ClMem as *const c_void,
            )
        };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clSetKernelArg(buf {idx}) failed ({rc})")));
        }
        Ok(())
    }

    fn set_arg_val<T>(&self, k: &Kernel, idx: u32, val: &T) -> crate::error::Result<()> {
        let rc = unsafe {
            (self.api.clSetKernelArg)(k.raw, idx, std::mem::size_of::<T>(), val as *const T as *const c_void)
        };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clSetKernelArg(val {idx}) failed ({rc})")));
        }
        Ok(())
    }

    fn run_1d(&self, k: &Kernel, global: usize) -> crate::error::Result<()> {
        let local = 128usize.min(self.info.max_work_group.max(1));
        let g = global.div_ceil(local) * local;
        let rc = unsafe {
            (self.api.clEnqueueNDRangeKernel)(
                self.queue,
                k.raw,
                1,
                ptr::null(),
                &g,
                &local,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clEnqueueNDRangeKernel(1D) failed ({rc})")));
        }
        Ok(())
    }

    fn run_2d(&self, k: &Kernel, gx: usize, gy: usize) -> crate::error::Result<()> {
        let lx = 16usize;
        let ly = 16usize;
        let g = [gx.div_ceil(lx) * lx, gy.div_ceil(ly) * ly];
        let l = [lx, ly];
        let rc = unsafe {
            (self.api.clEnqueueNDRangeKernel)(
                self.queue,
                k.raw,
                2,
                ptr::null(),
                g.as_ptr(),
                l.as_ptr(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clEnqueueNDRangeKernel(2D) failed ({rc})")));
        }
        Ok(())
    }

    fn finish(&self) -> crate::error::Result<()> {
        let rc = unsafe { (self.api.clFinish)(self.queue) };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clFinish failed ({rc})")));
        }
        Ok(())
    }
}

mod benchmark;
mod compute;
pub use compute::DescriptorMatches;

/// Parameters for solving one view inside a VRAM-resident level batch.
pub struct PmViewJob<'a> {
    pub ref_off: usize,
    pub rw: usize,
    pub rh: usize,
    pub rfocal: f32,
    pub rcx: f32,
    pub rcy: f32,
    pub src_params: Vec<f32>,
    pub n_src: usize,
    pub d_min: f32,
    pub d_max: f32,
    pub init_steps: i32,
    pub iters: i32,
    pub dil: i32,
    pub seed: u32,
    pub init_planes: Option<&'a [[f32; 4]]>,
}

impl PmViewJob<'_> {
    fn validate(&self, texels: usize) -> crate::error::Result<()> {
        // The kernel uses signed 32-bit indices into six-channel packed images.
        let fits = |offset: usize, w: usize, h: usize| {
            w.checked_mul(h).and_then(|n| offset.checked_add(n)).is_some_and(|end| end <= texels / 6)
        };
        if texels > i32::MAX as usize
            || texels % 6 != 0
            || !fits(self.ref_off, self.rw, self.rh)
            || self.init_planes.is_some_and(|p| p.len() != self.rw * self.rh)
        {
            return Err("invalid reference image or plane extent".into());
        }
        if self.n_src.checked_mul(18) != Some(self.src_params.len()) {
            return Err("expected 18 parameters per source image".into());
        }
        for src in self.src_params.chunks_exact(18) {
            if src[15..].iter().any(|&v| !v.is_finite() || v < 0. || v.fract() != 0.)
                || src[15] < 1.
                || src[16] < 1.
                || !fits(src[17] as usize, src[15] as usize, src[16] as usize)
            {
                return Err("invalid source image extent".into());
            }
        }
        Ok(())
    }
}

impl GpuContext {
    /// Batch-solve an entire MVS pyramid level with a SINGLE VRAM upload of `texels_all`.
    pub fn solve_patchmatch_level(
        &self,
        texels_all: &[f32],
        jobs: &[PmViewJob<'_>],
        do_planar_fill: bool,
    ) -> crate::error::Result<Vec<PlaneCostMap>> {
        let _guard = self.lock.lock().map_err(|_| "gpu lock poisoned")?;
        for job in jobs {
            job.validate(texels_all.len())?;
        }
        let b_tex = self.alloc_copy(texels_all, CL_MEM_READ_ONLY)?;
        let k_init = self.create_kernel("pm_init")?;
        let k_cb = self.create_kernel("pm_checkerboard")?;
        let k_fill = self.create_kernel("pm_planar_prior_fill")?;

        let mut results = Vec::with_capacity(jobs.len());
        for job in jobs {
            let n_pix = job.rw * job.rh;
            if job.n_src == 0 || n_pix == 0 || !(job.d_max).gt(&(job.d_min)) {
                results.push((vec![[0.0, 0.0, 0.0, 1.0]; n_pix], vec![2.0; n_pix]));
                continue;
            }
            let b_src = self.alloc_copy(&job.src_params, CL_MEM_READ_ONLY)?;
            let init_p: Vec<[f32; 4]> =
                job.init_planes.map(|s| s.to_vec()).unwrap_or_else(|| vec![[0.0, 0.0, 0.0, 1.0]; n_pix]);
            let init_c = vec![2.0f32; n_pix];
            let b_planes = self.alloc_copy(&init_p, CL_MEM_READ_WRITE)?;
            let b_costs = self.alloc_copy(&init_c, CL_MEM_READ_WRITE)?;

            let (ns_i, ro_i, rw_i, rh_i) =
                (job.n_src as c_int, job.ref_off as c_int, job.rw as c_int, job.rh as c_int);
            self.set_arg_buf(&k_init, 0, &b_tex)?;
            self.set_arg_buf(&k_init, 1, &b_src)?;
            self.set_arg_val(&k_init, 2, &ns_i)?;
            self.set_arg_val(&k_init, 3, &ro_i)?;
            self.set_arg_val(&k_init, 4, &rw_i)?;
            self.set_arg_val(&k_init, 5, &rh_i)?;
            self.set_arg_val(&k_init, 6, &job.rfocal)?;
            self.set_arg_val(&k_init, 7, &job.rcx)?;
            self.set_arg_val(&k_init, 8, &job.rcy)?;
            self.set_arg_val(&k_init, 9, &job.d_min)?;
            self.set_arg_val(&k_init, 10, &job.d_max)?;
            self.set_arg_val(&k_init, 11, &job.init_steps)?;
            self.set_arg_val(&k_init, 12, &job.dil)?;
            self.set_arg_val(&k_init, 13, &job.seed)?;
            self.set_arg_buf(&k_init, 14, &b_planes)?;
            self.set_arg_buf(&k_init, 15, &b_costs)?;
            self.run_2d(&k_init, job.rw, job.rh)?;

            self.set_arg_buf(&k_cb, 0, &b_tex)?;
            self.set_arg_buf(&k_cb, 1, &b_src)?;
            self.set_arg_val(&k_cb, 2, &ns_i)?;
            self.set_arg_val(&k_cb, 3, &ro_i)?;
            self.set_arg_val(&k_cb, 4, &rw_i)?;
            self.set_arg_val(&k_cb, 5, &rh_i)?;
            self.set_arg_val(&k_cb, 6, &job.rfocal)?;
            self.set_arg_val(&k_cb, 7, &job.rcx)?;
            self.set_arg_val(&k_cb, 8, &job.rcy)?;
            self.set_arg_val(&k_cb, 9, &job.d_min)?;
            self.set_arg_val(&k_cb, 10, &job.d_max)?;
            self.set_arg_val(&k_cb, 13, &job.dil)?;
            self.set_arg_val(&k_cb, 14, &job.seed)?;
            self.set_arg_buf(&k_cb, 15, &b_planes)?;
            self.set_arg_buf(&k_cb, 16, &b_costs)?;
            for it in 0..job.iters {
                for parity in 0..2 {
                    self.set_arg_val(&k_cb, 11, &(parity as c_int))?;
                    self.set_arg_val(&k_cb, 12, &(it as c_int))?;
                    self.run_2d(&k_cb, job.rw, job.rh)?;
                }
            }

            let mut out_p = vec![[0.0f32; 4]; n_pix];
            let mut out_c = vec![2.0f32; n_pix];
            if do_planar_fill {
                let b_planes2 = self.alloc_empty(n_pix * 16, CL_MEM_READ_WRITE)?;
                let b_costs2 = self.alloc_empty(n_pix * 4, CL_MEM_READ_WRITE)?;
                let fill_rad: c_int = ((job.rw.max(job.rh) / 14) as c_int).clamp(16, 48);
                self.set_arg_buf(&k_fill, 0, &b_tex)?;
                self.set_arg_val(&k_fill, 1, &ro_i)?;
                self.set_arg_val(&k_fill, 2, &rw_i)?;
                self.set_arg_val(&k_fill, 3, &rh_i)?;
                self.set_arg_val(&k_fill, 4, &job.rfocal)?;
                self.set_arg_val(&k_fill, 5, &job.rcx)?;
                self.set_arg_val(&k_fill, 6, &job.rcy)?;
                self.set_arg_val(&k_fill, 7, &job.d_min)?;
                self.set_arg_val(&k_fill, 8, &job.d_max)?;
                self.set_arg_val(&k_fill, 9, &fill_rad)?;
                self.set_arg_buf(&k_fill, 10, &b_planes)?;
                self.set_arg_buf(&k_fill, 11, &b_costs)?;
                self.set_arg_buf(&k_fill, 12, &b_planes2)?;
                self.set_arg_buf(&k_fill, 13, &b_costs2)?;
                self.run_2d(&k_fill, job.rw, job.rh)?;
                self.read_buf(&b_planes2, &mut out_p)?;
                self.read_buf(&b_costs2, &mut out_c)?;
            } else {
                self.read_buf(&b_planes, &mut out_p)?;
                self.read_buf(&b_costs, &mut out_c)?;
            }
            results.push((out_p, out_c));
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests;
