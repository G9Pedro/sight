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
const CL_DEVICE_NOT_FOUND: ClInt = -1;
const CL_PLATFORM_NOT_FOUND_KHR: ClInt = -1001;
const MAX_PLATFORMS: ClUint = 256;
const MAX_DEVICES: ClUint = 1024;
const MAX_DIMENSIONS: usize = 32;

const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_DEVICE_VENDOR: ClUint = 0x102C;
const CL_DRIVER_VERSION: ClUint = 0x102D;
const CL_DEVICE_VERSION: ClUint = 0x102F;
const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
const CL_DEVICE_MAX_CLOCK_FREQUENCY: ClUint = 0x100C;
const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
const CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: ClUint = 0x1003;
const CL_DEVICE_MAX_WORK_ITEM_SIZES: ClUint = 0x1005;
const CL_DEVICE_MAX_WORK_GROUP_SIZE: ClUint = 0x1004;

const CL_MEM_READ_WRITE: ClBitfield = 1 << 0;
const CL_MEM_WRITE_ONLY: ClBitfield = 1 << 1;
const CL_MEM_READ_ONLY: ClBitfield = 1 << 2;
const CL_MEM_COPY_HOST_PTR: ClBitfield = 1 << 5;

const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;
const CL_TRUE: ClUint = 1;

mod opencl;
use opencl::ClApi;

fn backend(message: impl Into<String>) -> crate::Error {
    crate::Error::Backend(message.into())
}

fn check(rc: ClInt, operation: &str) -> crate::error::Result<()> {
    if rc == CL_SUCCESS {
        Ok(())
    } else {
        Err(backend(format!("{operation} failed ({rc})")))
    }
}

#[cold]
fn report_release_error(what: &str, rc: ClInt) {
    // Destructors cannot propagate errors or panic if stderr is closed.
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "OpenCL: failed to release {what} ({rc})");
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
    // Rust drops fields in declaration order. Keep the API loaded through the final release.
    program: Handle,
    queue: Handle,
    context: Handle,
    api: ClApi,
    pub info: GpuInfo,
    item_limits: [usize; 2],
    lock: Mutex<()>,
}

// SAFETY: OpenCL 1.2 permits handle use and release from different threads.
// The library is owned by this context until every borrowed resource has gone.
unsafe impl Send for GpuContext {}
// SAFETY: OpenCL queue/buffer calls are thread-safe. Each dispatch owns its
// kernels (clSetKernelArg is not shared) and locks multi-call sequences.
unsafe impl Sync for GpuContext {}

type Release = unsafe extern "system" fn(*mut c_void) -> ClInt;

struct Handle {
    raw: *mut c_void,
    release: Release,
    name: &'static str,
}

impl Handle {
    fn created(
        raw: *mut c_void,
        rc: ClInt,
        release: Release,
        name: &'static str,
    ) -> crate::error::Result<Self> {
        if raw.is_null() {
            return Err(backend(format!("{name} returned null ({rc})")));
        }
        // Even a non-null handle accompanied by an error must be cleaned up.
        let owned = Self { raw, release, name };
        check(rc, name)?;
        Ok(owned)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: The unique owner pairs each non-null creation with its matching
        // release. The API outlives these fields, init locals and borrowed resources.
        let rc = unsafe { (self.release)(self.raw) };
        if rc != CL_SUCCESS {
            report_release_error(self.name, rc);
        }
    }
}

struct Kernel<'a> {
    handle: Handle,
    _owner: &'a GpuContext,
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

enum BufferInit<'a, T> {
    Empty(usize),
    Copy(&'a [T]),
}

pub struct GpuBuffer<'a> {
    handle: Handle,
    owner: &'a GpuContext,
    bytes: usize,
}

impl GpuBuffer<'_> {
    fn validate(&self, owner: &GpuContext, bytes: usize) -> crate::error::Result<()> {
        if !ptr::eq(owner, self.owner) || bytes > self.bytes {
            return Err(backend("foreign or undersized OpenCL buffer"));
        }
        Ok(())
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

static CTX: OnceLock<crate::error::Result<GpuContext>> = OnceLock::new();

fn enumerate(
    what: &str,
    cap: ClUint,
    query: impl Fn(ClUint, *mut *mut c_void, &mut ClUint) -> ClInt,
) -> crate::error::Result<Vec<*mut c_void>> {
    let mut count = 0;
    let rc = query(0, ptr::null_mut(), &mut count);
    if rc == CL_PLATFORM_NOT_FOUND_KHR {
        return Err(backend("no OpenCL platforms found (-1001)"));
    }
    if rc == CL_DEVICE_NOT_FOUND && what == "clGetDeviceIDs" {
        return Ok(Vec::new());
    }
    check(rc, what)?;
    if count > cap {
        return Err(backend(format!("invalid {what} count {count}")));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut ids = vec![ptr::null_mut(); count as usize];
    let mut actual = 0;
    check(query(count, ids.as_mut_ptr(), &mut actual), what)?;
    if actual != count || ids.iter().any(|id| id.is_null()) {
        return Err(backend(format!("invalid {what} handles or count")));
    }
    Ok(ids)
}

impl GpuContext {
    pub fn global() -> Option<&'static GpuContext> {
        if !gpu_enabled() {
            return None;
        }
        CTX.get_or_init(Self::init).as_ref().ok()
    }

    pub fn probe_status() -> Value {
        if !gpu_enabled() {
            return json!({ "available": false, "disabledBy": "SIGHT_DEVICE=cpu" });
        }
        Self::probe_with(&CTX, Self::init)
    }

    fn probe_with(
        cache: &OnceLock<crate::error::Result<Self>>,
        init: impl FnOnce() -> crate::error::Result<Self>,
    ) -> Value {
        match cache.get_or_init(init) {
            Ok(ctx) => ctx.info.to_json(),
            Err(err) => json!({ "available": false, "reason": err.to_string() }),
        }
    }

    fn init() -> crate::error::Result<Self> {
        Self::init_with_api(ClApi::load()?)
    }

    fn init_with_api(api: ClApi) -> crate::error::Result<Self> {
        let t0 = Instant::now();
        let plats = enumerate("clGetPlatformIDs", MAX_PLATFORMS, |n, out, count| {
            // SAFETY: enumerate provides a writable count and either null/0 or n handle slots.
            unsafe { (api.clGetPlatformIDs)(n, out, count) }
        })?;
        if plats.is_empty() {
            return Err(backend("no OpenCL platforms found"));
        }
        let mut best: Option<(u128, ClDeviceId, u32, u64)> = None;
        for plat in plats {
            let devices = enumerate("clGetDeviceIDs", MAX_DEVICES, |n, out, count| {
                // SAFETY: plat was enumerated and is non-null. Output storage is bounded as above.
                unsafe { (api.clGetDeviceIDs)(plat, CL_DEVICE_TYPE_GPU, n, out, count) }
            })?;
            for dev in devices {
                let units: u32 = api.device_word(dev, CL_DEVICE_MAX_COMPUTE_UNITS)?;
                let vram = api.device_word::<u64>(dev, CL_DEVICE_GLOBAL_MEM_SIZE)? / (1024 * 1024);
                let score = u128::from(units.max(1)) * u128::from(vram.max(1));
                if best.is_none_or(|(prev, ..)| score > prev) {
                    best = Some((score, dev, units, vram));
                }
            }
        }
        let Some((_, dev, compute_units, vram_mb)) = best else {
            return Err(backend("no OpenCL GPU device found"));
        };
        let dims = api.device_word::<u32>(dev, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS)? as usize;
        if !(2..=MAX_DIMENSIONS).contains(&dims) {
            return Err(backend("invalid OpenCL work item dimension count"));
        }
        let mut limits = [0usize; MAX_DIMENSIONS];
        api.device_values(dev, CL_DEVICE_MAX_WORK_ITEM_SIZES, &mut limits[..dims])?;
        let max_work_group = api.device_word::<usize>(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE)?;
        if max_work_group == 0 || limits[..dims].contains(&0) {
            return Err(backend("invalid OpenCL work group limits"));
        }
        let mut info = GpuInfo {
            name: api.device_str(dev, CL_DEVICE_NAME)?,
            vendor: api.device_str(dev, CL_DEVICE_VENDOR)?,
            driver: api.device_str(dev, CL_DRIVER_VERSION)?,
            opencl_version: api.device_str(dev, CL_DEVICE_VERSION)?,
            compute_units,
            max_clock_mhz: api.device_word(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY)?,
            vram_mb,
            max_work_group,
            compile_ms: 0.,
        };

        let mut err = 0;
        // SAFETY: One enumerated device, no callback or properties, writable error slot.
        let raw = unsafe { (api.clCreateContext)(ptr::null(), 1, &dev, None, ptr::null_mut(), &mut err) };
        let context = Handle::created(raw, err, api.clReleaseContext, "clCreateContext")?;
        // SAFETY: The live context was created for dev. Zero selects an in-order queue.
        let raw = unsafe { (api.clCreateCommandQueue)(context.raw, dev, 0, &mut err) };
        let queue = Handle::created(raw, err, api.clReleaseCommandQueue, "clCreateCommandQueue")?;
        let src = KERNELS_SRC.as_ptr().cast::<c_char>();
        let len = KERNELS_SRC.len();
        // SAFETY: One static source string with explicit byte length, copied during creation.
        let raw = unsafe { (api.clCreateProgramWithSource)(context.raw, 1, &src, &len, &mut err) };
        let program = Handle::created(raw, err, api.clReleaseProgram, "clCreateProgramWithSource")?;
        let opts = c"-cl-fast-relaxed-math -cl-mad-enable";
        // SAFETY: The program and its device are live, options are terminated, and no callback escapes.
        let rc = unsafe { (api.clBuildProgram)(program.raw, 1, &dev, opts.as_ptr(), None, ptr::null_mut()) };
        if rc != CL_SUCCESS {
            let log = api.build_log(program.raw, dev).unwrap_or_else(|err| format!("log unavailable: {err}"));
            return Err(backend(format!("OpenCL kernel build failed ({rc}): {log}")));
        }
        info.compile_ms = t0.elapsed().as_secs_f64() * 1000.;
        Ok(Self {
            program,
            queue,
            context,
            api,
            info,
            item_limits: [limits[0], limits[1]],
            lock: Mutex::new(()),
        })
    }

    pub fn alloc_copy<T: DeviceValue>(
        &self,
        data: &[T],
        flags: ClBitfield,
    ) -> crate::error::Result<GpuBuffer<'_>> {
        self.allocate(flags, BufferInit::Copy(data))
    }

    pub fn alloc_empty(&self, bytes: usize, flags: ClBitfield) -> crate::error::Result<GpuBuffer<'_>> {
        self.allocate(flags, BufferInit::<u8>::Empty(bytes))
    }

    fn allocate<T: DeviceValue>(
        &self,
        flags: ClBitfield,
        init: BufferInit<'_, T>,
    ) -> crate::error::Result<GpuBuffer<'_>> {
        let (bytes, src) = match init {
            BufferInit::Copy(data) => (std::mem::size_of_val(data), data.as_ptr().cast_mut().cast()),
            BufferInit::Empty(bytes) => (bytes, ptr::null_mut::<c_void>()),
        };
        // Never allow CL_MEM_USE_HOST_PTR to retain a borrowed Rust slice.
        if flags & !(CL_MEM_READ_WRITE | CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY) != 0
            || flags.count_ones() > 1
            || bytes > isize::MAX as usize
        {
            return Err(backend("invalid OpenCL buffer flags or size"));
        }
        let (flags, size, host) = if bytes == 0 {
            (flags, 4, ptr::null_mut())
        } else if src.is_null() {
            (flags, bytes, src)
        } else {
            (flags | CL_MEM_COPY_HOST_PTR, bytes, src)
        };
        let mut err = 0;
        // SAFETY: host is null or points to exactly size initialized DeviceValue bytes
        // copied synchronously by CL_MEM_COPY_HOST_PTR. The context owns the API.
        let raw = unsafe { (self.api.clCreateBuffer)(self.context.raw, flags, size, host, &mut err) };
        let handle = Handle::created(raw, err, self.api.clReleaseMemObject, "clCreateBuffer")?;
        Ok(GpuBuffer { handle, bytes, owner: self })
    }

    pub fn write_buf<T: DeviceValue>(&self, buf: &GpuBuffer, data: &[T]) -> crate::error::Result<()> {
        let bytes = std::mem::size_of_val(data);
        buf.validate(self, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Both buffers cover bytes. CL_TRUE completes the copy before data is released.
        let rc = unsafe {
            (self.api.clEnqueueWriteBuffer)(
                self.queue.raw,
                buf.handle.raw,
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
        let bytes = std::mem::size_of_val(out);
        buf.validate(self, bytes)?;
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: The destination is exclusively borrowed and accepts all bit patterns.
        // The validated transfer blocks until OpenCL has stopped writing to it.
        let rc = unsafe {
            (self.api.clEnqueueReadBuffer)(
                self.queue.raw,
                buf.handle.raw,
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

    fn create_kernel(&self, name: &str) -> crate::error::Result<Kernel<'_>> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut err = 0;
        // SAFETY: program is built, cname lives for the call and err is writable.
        let raw = unsafe { (self.api.clCreateKernel)(self.program.raw, cname.as_ptr(), &mut err) };
        let handle = Handle::created(raw, err, self.api.clReleaseKernel, "clCreateKernel")?;
        Ok(Kernel { handle, _owner: self })
    }

    fn set_arg_buf(&self, k: &Kernel, idx: u32, buf: &GpuBuffer) -> crate::error::Result<()> {
        buf.validate(self, 0)?;
        // SAFETY: The call copies one cl_mem handle. The caller keeps buf alive through enqueue.
        let rc = unsafe {
            (self.api.clSetKernelArg)(
                k.handle.raw,
                idx,
                std::mem::size_of::<ClMem>(),
                &buf.handle.raw as *const ClMem as *const c_void,
            )
        };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clSetKernelArg(buf {idx}) failed ({rc})")));
        }
        Ok(())
    }

    fn set_arg_val<T: DeviceValue>(&self, k: &Kernel, idx: u32, val: &T) -> crate::error::Result<()> {
        // SAFETY: DeviceValue excludes padding and references. The API copies val during the call.
        let rc = unsafe {
            (self.api.clSetKernelArg)(
                k.handle.raw,
                idx,
                std::mem::size_of::<T>(),
                val as *const T as *const c_void,
            )
        };
        if rc != CL_SUCCESS {
            return Err(crate::Error::Backend(format!("clSetKernelArg(val {idx}) failed ({rc})")));
        }
        Ok(())
    }

    fn run_1d(&self, k: &Kernel, global: usize) -> crate::error::Result<()> {
        let local = 128.min(self.info.max_work_group).min(self.item_limits[0]);
        self.enqueue(k, [global], [local])
    }

    fn run_2d(&self, k: &Kernel, gx: usize, gy: usize) -> crate::error::Result<()> {
        let limit = self.info.max_work_group;
        let x = 16.min(self.item_limits[0]).min(limit);
        let y = 16.min(self.item_limits[1]).min(limit / x.max(1));
        self.enqueue(k, [gx, gy], [x, y])
    }

    fn enqueue<const D: usize>(
        &self,
        k: &Kernel,
        mut global: [usize; D],
        local: [usize; D],
    ) -> crate::error::Result<()> {
        for (g, &l) in global.iter_mut().zip(&local) {
            if *g == 0 || l == 0 {
                return Err(backend("empty OpenCL range or work group"));
            }
            // All embedded kernels narrow get_global_id to a signed int, including padded threads.
            *g = g
                .div_ceil(l)
                .checked_mul(l)
                .filter(|&n| n <= c_int::MAX as usize)
                .ok_or_else(|| backend("OpenCL range exceeds kernel index width"))?;
        }
        // SAFETY: Both arrays have D nonzero entries, padded to exact multiples.
        // The kernel and all argument buffers are live, and no events are requested.
        let rc = unsafe {
            (self.api.clEnqueueNDRangeKernel)(
                self.queue.raw,
                k.handle.raw,
                D as ClUint,
                ptr::null(),
                global.as_ptr(),
                local.as_ptr(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        check(rc, "clEnqueueNDRangeKernel")
    }

    fn finish(&self) -> crate::error::Result<()> {
        // SAFETY: The owned queue remains live while previous commands complete.
        check(unsafe { (self.api.clFinish)(self.queue.raw) }, "clFinish")
    }
}

fn kernel_int(value: usize) -> crate::error::Result<c_int> {
    value.try_into().map_err(|_| backend("value exceeds OpenCL int range"))
}

fn buffer_bytes<T>(count: usize) -> crate::error::Result<usize> {
    count
        .checked_mul(std::mem::size_of::<T>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| backend("buffer exceeds addressable range"))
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
            w != 0
                && h != 0
                && w.checked_mul(h).and_then(|n| offset.checked_add(n)).is_some_and(|end| end <= texels / 6)
        };
        if texels > i32::MAX as usize
            || texels % 6 != 0
            || !fits(self.ref_off, self.rw, self.rh)
            || self.init_planes.is_some_and(|p| p.len() != self.rw * self.rh)
        {
            return Err("invalid reference image or plane extent".into());
        }
        buffer_bytes::<[f32; 4]>(self.rw * self.rh)?;
        // The device samples +/- 2*dil from any reference coordinate.
        if self.dil <= 0
            || self.dil > (i32::MAX - kernel_int(self.rw.max(self.rh))?) / 2
            || self.init_steps < 0
            || self.iters < 0
            || self.rfocal <= 0.
            || ![self.rfocal, self.rcx, self.rcy, self.d_min, self.d_max].iter().all(|x| x.is_finite())
        {
            return Err("invalid PatchMatch camera or search parameters".into());
        }
        if self.n_src > 8 || self.n_src.checked_mul(18) != Some(self.src_params.len()) {
            return Err("expected 18 parameters per source image".into());
        }
        for src in self.src_params.chunks_exact(18) {
            if !src.iter().all(|v| v.is_finite())
                || src[15..].iter().any(|&v| v < 0. || v.fract() != 0. || v >= 2147483648.)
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
            if job.n_src == 0 || !(job.d_max).gt(&(job.d_min)) {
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
                (kernel_int(job.n_src)?, kernel_int(job.ref_off)?, kernel_int(job.rw)?, kernel_int(job.rh)?);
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
                for parity in 0i32..2 {
                    self.set_arg_val(&k_cb, 11, &parity)?;
                    self.set_arg_val(&k_cb, 12, &it)?;
                    self.run_2d(&k_cb, job.rw, job.rh)?;
                }
            }

            let mut out_p = vec![[0.0f32; 4]; n_pix];
            let mut out_c = vec![2.0f32; n_pix];
            if do_planar_fill {
                let b_planes2 = self.alloc_empty(n_pix * 16, CL_MEM_READ_WRITE)?;
                let b_costs2 = self.alloc_empty(n_pix * 4, CL_MEM_READ_WRITE)?;
                let fill_rad: c_int = (rw_i.max(rh_i) / 14).clamp(16, 48);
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
mod faults;
#[cfg(test)]
mod tests;
