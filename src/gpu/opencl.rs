//! The library owns the lifetime of every resolved symbol. Binding is all-or-nothing.
use super::*;
use std::ptr::NonNull;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExA(name: *const c_char, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

pub(super) struct Library(NonNull<c_void>);

impl Library {
    fn open(candidates: &[&str]) -> Option<Self> {
        candidates.iter().find_map(|name| {
            let name = CString::new(*name).ok()?;
            #[cfg(windows)]
            // SAFETY: The name is NUL-terminated. Restrict loading to System32 (LOAD_LIBRARY_SEARCH_SYSTEM32).
            let handle = unsafe { LoadLibraryExA(name.as_ptr(), ptr::null_mut(), 0x800) };
            #[cfg(unix)]
            // SAFETY: The name lives through dlopen. RTLD_NOW resolves dependencies before we call them.
            let handle = unsafe { dlopen(name.as_ptr(), 2) };
            NonNull::new(handle).map(Self)
        })
    }

    fn symbol(&self, name: &str) -> Option<*mut c_void> {
        let name = CString::new(name).ok()?;
        #[cfg(windows)]
        // SAFETY: We still own the loaded module and the NUL-terminated name.
        let p = unsafe { GetProcAddress(self.0.as_ptr(), name.as_ptr()) };
        #[cfg(unix)]
        // SAFETY: We still own the loaded module and the NUL-terminated name.
        let p = unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}

#[cfg(test)]
thread_local! { static CLOSED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

impl Drop for Library {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: One release for the owned LoadLibraryExA reference, after the last symbol use.
        let failed = unsafe { FreeLibrary(self.0.as_ptr()) == 0 };
        #[cfg(unix)]
        // SAFETY: One release for the owned dlopen reference, after the last symbol use.
        let failed = unsafe { dlclose(self.0.as_ptr()) != 0 };
        #[cfg(test)]
        if !failed {
            CLOSED.set(CLOSED.get() + 1);
        }
        if failed {
            report_release_error("OpenCL library", -1);
        }
    }
}

pub(super) type ContextCallback =
    Option<unsafe extern "system" fn(*const c_char, *const c_void, usize, *mut c_void)>;
pub(super) type BuildCallback = Option<unsafe extern "system" fn(ClProgram, *mut c_void)>;
pub(super) type ClEvent = *mut c_void;

// One declaration supplies the ABI, symbol name and destination pointer type.
macro_rules! opencl_api {
    ($($name:ident: $signature:ty),+ $(,)?) => {
        #[allow(non_snake_case)]
        pub(super) struct ClApi {
            $(pub(super) $name: $signature,)+
            // None only for Rust stubs. NonNull keeps this the size of a pointer.
            pub(super) _library: Option<Library>,
        }
        impl ClApi {
            fn bind(library: Library) -> crate::error::Result<Self> {
                Ok(Self {
                    $($name: {
                        let symbol = library.symbol(stringify!($name))
                            .ok_or_else(|| backend(format!("OpenCL symbol missing: {}", stringify!($name))))?;
                        // SAFETY: The field names and system ABI signatures below follow OpenCL 1.2.
                        unsafe { std::mem::transmute::<*mut c_void, $signature>(symbol) }
                    }),+,
                    _library: Some(library),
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
        ContextCallback,
        *mut c_void,
        *mut ClInt,
    ) -> ClContext,
    clReleaseContext: Release,
    clReleaseCommandQueue: Release,
    clReleaseProgram: Release,
    clCreateCommandQueue:
        unsafe extern "system" fn(ClContext, ClDeviceId, ClBitfield, *mut ClInt) -> ClCommandQueue,
    clCreateBuffer: unsafe extern "system" fn(ClContext, ClBitfield, usize, *mut c_void, *mut ClInt) -> ClMem,
    clReleaseMemObject: Release,
    clEnqueueWriteBuffer: unsafe extern "system" fn(
        ClCommandQueue,
        ClMem,
        ClUint,
        usize,
        usize,
        *const c_void,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    clEnqueueReadBuffer: unsafe extern "system" fn(
        ClCommandQueue,
        ClMem,
        ClUint,
        usize,
        usize,
        *mut c_void,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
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
        BuildCallback,
        *mut c_void,
    ) -> ClInt,
    clGetProgramBuildInfo:
        unsafe extern "system" fn(ClProgram, ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt,
    clCreateKernel: unsafe extern "system" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel,
    clReleaseKernel: Release,
    clSetKernelArg: unsafe extern "system" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt,
    clEnqueueNDRangeKernel: unsafe extern "system" fn(
        ClCommandQueue,
        ClKernel,
        ClUint,
        *const usize,
        *const usize,
        *const usize,
        ClUint,
        *const ClEvent,
        *mut ClEvent,
    ) -> ClInt,
    clFinish: unsafe extern "system" fn(ClCommandQueue) -> ClInt,
}

impl ClApi {
    pub(super) fn load() -> crate::error::Result<Self> {
        #[cfg(windows)]
        let candidates = &["OpenCL.dll"];
        #[cfg(target_os = "macos")]
        let candidates = &["/System/Library/Frameworks/OpenCL.framework/OpenCL"];
        #[cfg(all(unix, not(target_os = "macos")))]
        let candidates = &["libOpenCL.so.1", "libOpenCL.so"];

        let h = Library::open(candidates).ok_or_else(|| backend("OpenCL runtime library not found"))?;
        Self::bind(h)
    }

    pub(super) fn device_str(&self, dev: ClDeviceId, param: ClUint) -> crate::error::Result<String> {
        query_string("clGetDeviceInfo", 64 * 1024, |size, out, actual| {
            // SAFETY: dev was enumerated, and query_string supplies either null/0 or a writable byte buffer.
            unsafe { (self.clGetDeviceInfo)(dev, param, size, out, actual) }
        })
    }

    pub(super) fn build_log(&self, program: ClProgram, dev: ClDeviceId) -> crate::error::Result<String> {
        query_string("clGetProgramBuildInfo", 1024 * 1024, |size, out, actual| {
            // SAFETY: The program and device are live, and query_string bounds both output pointers.
            unsafe { (self.clGetProgramBuildInfo)(program, dev, CL_PROGRAM_BUILD_LOG, size, out, actual) }
        })
    }

    pub(super) fn device_values<T: InfoWord>(
        &self,
        dev: ClDeviceId,
        param: ClUint,
        out: &mut [T],
    ) -> crate::error::Result<()> {
        let size = std::mem::size_of_val(out);
        let mut actual = 0;
        // SAFETY: out contains only unsigned integers, all bit patterns valid. Size is in bytes.
        let rc = unsafe { (self.clGetDeviceInfo)(dev, param, size, out.as_mut_ptr().cast(), &mut actual) };
        check(rc, "clGetDeviceInfo")?;
        if actual != size {
            return Err(backend(format!("invalid clGetDeviceInfo size {actual} for {param:#x}")));
        }
        Ok(())
    }

    pub(super) fn device_word<T: InfoWord>(&self, dev: ClDeviceId, param: ClUint) -> crate::error::Result<T> {
        let mut value = T::default();
        self.device_values(dev, param, std::slice::from_mut(&mut value))?;
        Ok(value)
    }
}

// Private to this module tree. No references, padding or invalid bit patterns.
pub(super) trait InfoWord: Default + Copy {}
impl InfoWord for u32 {}
impl InfoWord for u64 {}
impl InfoWord for usize {}

fn query_string(
    what: &str,
    limit: usize,
    query: impl Fn(usize, *mut c_void, &mut usize) -> ClInt,
) -> crate::error::Result<String> {
    let mut size = 0;
    check(query(0, ptr::null_mut(), &mut size), what)?;
    if !(1..=limit).contains(&size) {
        return Err(backend(format!("invalid {what} string size {size}")));
    }
    let mut buf = vec![0u8; size];
    let mut actual = 0;
    check(query(size, buf.as_mut_ptr().cast(), &mut actual), what)?;
    let bytes = buf.get(..actual).ok_or_else(|| backend(format!("oversized {what} result {actual}")))?;
    let string = CStr::from_bytes_with_nul(bytes).map_err(|_| backend(format!("invalid {what} string")))?;
    Ok(string.to_string_lossy().trim().to_owned())
}

#[cfg(all(test, any(windows, target_os = "linux", target_os = "macos")))]
#[test]
fn missing_symbol_closes_library() {
    #[cfg(windows)]
    let name = "kernel32.dll";
    #[cfg(target_os = "linux")]
    let name = "libm.so.6";
    #[cfg(target_os = "macos")]
    let name = "/usr/lib/libSystem.B.dylib";
    let before = CLOSED.get();
    let library = Library::open(&[name]).unwrap();
    assert!(ClApi::bind(library).is_err());
    assert_eq!(CLOSED.get(), before + 1);
}
