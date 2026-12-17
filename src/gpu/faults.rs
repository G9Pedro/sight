//! An in-process ICD for exercising the real ABI and initialization path.
//! All stub calls are synchronous. Tests on different harness threads are independent.
use super::opencl::{BuildCallback, ClEvent, ContextCallback};
use super::*;
use std::cell::RefCell;

const FAIL: ClInt = -42;
const CONTEXT: usize = 1;
const QUEUE: usize = 2;
const PROGRAM: usize = 3;
const BUFFER: usize = 4;
const KERNEL: usize = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Query {
    #[default]
    Normal,
    Count(u32),
    Absent,
    Null,
    Changed,
    SizeError,
    DataError,
    Size(usize),
    Actual(usize),
    Unterminated,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Fault {
    #[default]
    None,
    Platforms(Query),
    Devices(Query),
    Info(Query),
    NumericError,
    NumericSize,
    Dimensions(u32),
    Limits(usize, usize, usize),
    CreateError(usize),
    NullSuccess(usize),
    HandleWithError(usize),
    Build(Query),
    Dispatch,
}

#[derive(Default)]
struct State {
    fault: Fault,
    probes: usize,
    created: Vec<usize>,
    released: Vec<usize>,
    ranges: Vec<(Vec<usize>, Vec<usize>)>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

fn fault() -> Fault {
    STATE.with_borrow(|s| s.fault)
}

fn api(fault: Fault) -> ClApi {
    STATE.with_borrow_mut(|s| *s = State { fault, ..State::default() });
    ClApi {
        _library: None,
        clGetPlatformIDs: platforms,
        clGetDeviceIDs: devices,
        clGetDeviceInfo: info,
        clCreateContext: context,
        clReleaseContext: release::<CONTEXT>,
        clCreateCommandQueue: queue,
        clReleaseCommandQueue: release::<QUEUE>,
        clCreateProgramWithSource: program,
        clReleaseProgram: release::<PROGRAM>,
        clBuildProgram: build,
        clGetProgramBuildInfo: log,
        clCreateKernel: kernel,
        clReleaseKernel: release::<KERNEL>,
        clCreateBuffer: buffer,
        clReleaseMemObject: release::<BUFFER>,
        clEnqueueWriteBuffer: write,
        clEnqueueReadBuffer: read,
        clSetKernelArg: argument,
        clEnqueueNDRangeKernel: enqueue,
        clFinish: finish,
    }
}

fn output<T>(slot: *mut T, value: T) {
    if !slot.is_null() {
        // SAFETY: Only called by the stubs below with a matching writable
        // scalar output or the first slot of a nonempty enumeration buffer.
        unsafe { slot.write(value) };
    }
}

fn ids(q: Query, n: u32, out: *mut *mut c_void, count: *mut u32) -> ClInt {
    if n == 0 {
        output(count, if let Query::Count(n) = q { n } else { 1 });
        if q == Query::SizeError {
            return FAIL;
        }
    } else {
        output(count, if q == Query::Changed { 2 } else { 1 });
        if q != Query::Null {
            output(out, ptr::dangling_mut());
        }
        if q == Query::DataError {
            return FAIL;
        }
    }
    CL_SUCCESS
}

extern "system" fn platforms(n: u32, out: *mut ClPlatformId, count: *mut u32) -> ClInt {
    if n == 0 {
        STATE.with_borrow_mut(|s| s.probes += 1);
    }
    let q = match fault() {
        Fault::Platforms(Query::Absent) => return CL_PLATFORM_NOT_FOUND_KHR,
        Fault::Platforms(q) => q,
        _ => Query::Normal,
    };
    ids(q, n, out, count)
}

extern "system" fn devices(
    plat: ClPlatformId,
    _: ClBitfield,
    n: u32,
    out: *mut ClDeviceId,
    count: *mut u32,
) -> ClInt {
    if plat.is_null() {
        return FAIL;
    }
    let q = match fault() {
        Fault::Devices(Query::Absent) => return CL_DEVICE_NOT_FOUND,
        Fault::Devices(q) => q,
        _ => Query::Normal,
    };
    ids(q, n, out, count)
}

fn bytes(data: &[u8], q: Query, size: usize, out: *mut c_void, actual: *mut usize) -> ClInt {
    if size == 0 {
        output(actual, if let Query::Size(n) = q { n } else { data.len() });
        if q == Query::SizeError {
            return FAIL;
        }
    } else {
        if out.is_null() || data.len() > size {
            return FAIL;
        }
        // SAFETY: The ICD caller lends size writable bytes, distinct from the
        // local fixture. Corrupt lengths affect metadata only, never this copy.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), out.cast(), data.len()) };
        output(actual, if let Query::Actual(n) = q { n } else { data.len() });
        if q == Query::DataError {
            return FAIL;
        }
    }
    CL_SUCCESS
}

fn string(q: Query, size: usize, out: *mut c_void, actual: *mut usize) -> ClInt {
    bytes(if q == Query::Unterminated { b"bad" } else { b"ok\0" }, q, size, out, actual)
}

extern "system" fn info(
    dev: ClDeviceId,
    key: u32,
    size: usize,
    out: *mut c_void,
    actual: *mut usize,
) -> ClInt {
    if dev.is_null() {
        return FAIL;
    }
    let (group, x, y) = match fault() {
        Fault::Limits(g, x, y) => (g, x, y),
        Fault::NumericError => return FAIL,
        _ => (256, 256, 256),
    };
    let q = if fault() == Fault::NumericSize { Query::Actual(0) } else { Query::Normal };
    let word = |data: &[u8]| bytes(data, q, size, out, actual);
    match key {
        CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS => {
            let dims = if let Fault::Dimensions(d) = fault() { d } else { 3 };
            word(&dims.to_ne_bytes())
        }
        CL_DEVICE_MAX_WORK_ITEM_SIZES => {
            word(&[x.to_ne_bytes(), y.to_ne_bytes(), 1usize.to_ne_bytes()].concat())
        }
        CL_DEVICE_MAX_WORK_GROUP_SIZE => word(&group.to_ne_bytes()),
        CL_DEVICE_MAX_COMPUTE_UNITS | CL_DEVICE_MAX_CLOCK_FREQUENCY => word(&u32::MAX.to_ne_bytes()),
        CL_DEVICE_GLOBAL_MEM_SIZE => word(&u64::MAX.to_ne_bytes()),
        CL_DEVICE_NAME | CL_DEVICE_VENDOR | CL_DRIVER_VERSION | CL_DEVICE_VERSION => {
            let q = if let Fault::Info(q) = fault() { q } else { Query::Normal };
            string(q, size, out, actual)
        }
        _ => FAIL,
    }
}

fn create(kind: usize, err: *mut ClInt) -> *mut c_void {
    let f = fault();
    output(err, if f == Fault::CreateError(kind) || f == Fault::HandleWithError(kind) { FAIL } else { 0 });
    if f == Fault::CreateError(kind) || f == Fault::NullSuccess(kind) {
        return ptr::null_mut();
    }
    STATE.with_borrow_mut(|s| s.created.push(kind));
    // Opaque IDs are never dereferenced.
    ptr::without_provenance_mut(kind)
}

extern "system" fn release<const KIND: usize>(raw: *mut c_void) -> ClInt {
    if raw.addr() != KIND {
        return FAIL;
    }
    STATE.with_borrow_mut(|s| s.released.push(KIND));
    CL_SUCCESS
}

extern "system" fn context(
    _: *const isize,
    _: u32,
    _: *const ClDeviceId,
    _: ContextCallback,
    _: *mut c_void,
    err: *mut i32,
) -> ClContext {
    create(CONTEXT, err)
}
extern "system" fn queue(_: ClContext, _: ClDeviceId, _: ClBitfield, err: *mut i32) -> ClCommandQueue {
    create(QUEUE, err)
}
extern "system" fn program(
    _: ClContext,
    _: u32,
    _: *const *const c_char,
    _: *const usize,
    err: *mut i32,
) -> ClProgram {
    create(PROGRAM, err)
}
extern "system" fn kernel(_: ClProgram, _: *const c_char, err: *mut i32) -> ClKernel {
    create(KERNEL, err)
}
extern "system" fn buffer(_: ClContext, _: ClBitfield, _: usize, _: *mut c_void, err: *mut i32) -> ClMem {
    create(BUFFER, err)
}
extern "system" fn build(
    _: ClProgram,
    _: u32,
    _: *const ClDeviceId,
    _: *const c_char,
    _: BuildCallback,
    _: *mut c_void,
) -> ClInt {
    if matches!(fault(), Fault::Build(_)) {
        FAIL
    } else {
        CL_SUCCESS
    }
}
extern "system" fn log(
    _: ClProgram,
    _: ClDeviceId,
    _: u32,
    size: usize,
    out: *mut c_void,
    actual: *mut usize,
) -> ClInt {
    if let Fault::Build(q) = fault() {
        string(q, size, out, actual)
    } else {
        FAIL
    }
}
extern "system" fn enqueue(
    _: ClCommandQueue,
    _: ClKernel,
    dims: u32,
    _: *const usize,
    global: *const usize,
    local: *const usize,
    _: u32,
    _: *const ClEvent,
    _: *mut ClEvent,
) -> ClInt {
    if !(1..=2).contains(&dims) || global.is_null() || local.is_null() {
        return FAIL;
    }
    // SAFETY: enqueue lends two arrays of exactly dims elements during this call.
    let copy = |p| unsafe { std::slice::from_raw_parts(p, dims as usize).to_vec() };
    STATE.with_borrow_mut(|s| s.ranges.push((copy(global), copy(local))));
    if fault() == Fault::Dispatch {
        FAIL
    } else {
        CL_SUCCESS
    }
}
extern "system" fn read(
    _: ClCommandQueue,
    _: ClMem,
    _: u32,
    _: usize,
    _: usize,
    _: *mut c_void,
    _: u32,
    _: *const ClEvent,
    _: *mut ClEvent,
) -> ClInt {
    FAIL
}
extern "system" fn write(
    _: ClCommandQueue,
    _: ClMem,
    _: u32,
    _: usize,
    _: usize,
    _: *const c_void,
    _: u32,
    _: *const ClEvent,
    _: *mut ClEvent,
) -> ClInt {
    FAIL
}
extern "system" fn argument(_: ClKernel, _: u32, _: usize, _: *const c_void) -> ClInt {
    FAIL
}
extern "system" fn finish(_: ClCommandQueue) -> ClInt {
    FAIL
}

fn failed_init(fault: Fault, expected: &[usize]) -> String {
    let result = GpuContext::init_with_api(api(fault));
    let Err(error) = result else { panic!("unexpected ICD success for {fault:?}") };
    STATE.with_borrow(|s| {
        assert_eq!(s.created, expected, "{fault:?}");
        assert!(s.released.iter().eq(expected.iter().rev()), "{fault:?}: {:?}", s.released);
    });
    error.to_string()
}

#[test]
fn enumeration_rejects_missing_corrupt_or_changing_ids() {
    for query in
        [Query::Absent, Query::Count(0), Query::Null, Query::Changed, Query::SizeError, Query::DataError]
    {
        for f in [Fault::Platforms(query), Fault::Devices(query)] {
            let message = failed_init(f, &[]);
            if matches!(query, Query::SizeError | Query::DataError) {
                assert!(message.contains("-42"), "{message}");
            }
        }
    }
    failed_init(Fault::Platforms(Query::Count(MAX_PLATFORMS + 1)), &[]);
    failed_init(Fault::Devices(Query::Count(MAX_DEVICES + 1)), &[]);
    assert!(failed_init(Fault::Platforms(Query::Absent), &[]).contains("-1001"));
}

const BAD_STRINGS: [Query; 9] = [
    Query::SizeError,
    Query::DataError,
    Query::Unterminated,
    Query::Size(0),
    Query::Size(usize::MAX),
    Query::Size(1 << 30),
    Query::Actual(0),
    Query::Actual(4),
    Query::Actual(usize::MAX),
];

#[test]
fn invalid_device_info_never_reaches_context_creation() {
    for q in BAD_STRINGS {
        let msg = failed_init(Fault::Info(q), &[]);
        assert!(msg.contains("clGetDeviceInfo"), "{msg}");
        if matches!(q, Query::SizeError | Query::DataError) {
            assert!(msg.contains("-42"));
        }
    }
    for f in [
        Fault::NumericError,
        Fault::NumericSize,
        Fault::Dimensions(0),
        Fault::Dimensions(1),
        Fault::Dimensions(u32::MAX),
        Fault::Limits(0, 1, 1),
        Fault::Limits(16, 0, 1),
        Fault::Limits(16, 1, 0),
    ] {
        failed_init(f, &[]);
    }
}

#[test]
fn partial_creation_failures_release_every_handle_once_in_reverse_order() {
    let handles = [CONTEXT, QUEUE, PROGRAM];
    for (index, kind) in handles.into_iter().enumerate() {
        failed_init(Fault::NullSuccess(kind), &handles[..index]);
        assert!(failed_init(Fault::CreateError(kind), &handles[..index]).contains("-42"));
        failed_init(Fault::HandleWithError(kind), &handles[..=index]);
    }
    drop(GpuContext::init_with_api(api(Fault::None)).unwrap());
    STATE.with_borrow(|s| assert_eq!(s.released, [PROGRAM, QUEUE, CONTEXT]));
}

#[test]
fn failed_build_retains_original_error_and_bounds_log() {
    let expected = &[CONTEXT, QUEUE, PROGRAM];
    assert!(failed_init(Fault::Build(Query::Normal), expected).ends_with(": ok"));
    for q in BAD_STRINGS {
        let msg = failed_init(Fault::Build(q), expected);
        assert!(msg.contains("build failed (-42)") && msg.contains("clGetProgramBuildInfo"), "{msg}");
        if matches!(q, Query::SizeError | Query::DataError) {
            assert!(msg.ends_with("failed (-42)"));
        }
    }
}

#[test]
fn probe_status_reuses_negative_result() {
    let cache = OnceLock::new();
    let mut first = Some(api(Fault::Platforms(Query::Absent)));
    for _ in 0..3 {
        let status = GpuContext::probe_with(&cache, || GpuContext::init_with_api(first.take().unwrap()));
        assert_eq!(status["available"], false);
        assert!(status["reason"].as_str().unwrap().contains("-1001"));
    }
    STATE.with_borrow(|s| assert_eq!(s.probes, 1));
}

#[test]
fn groups_respect_total_and_per_axis_limits_including_padding() {
    for (group, x, y) in
        [(1, 1, 1), (16, 128, 128), (64, 64, 64), (256, 3, 5), (512, 1024, 2), (1024, 1024, 1024)]
    {
        let gpu = GpuContext::init_with_api(api(Fault::Limits(group, x, y))).unwrap();
        let k = gpu.create_kernel("test").unwrap();
        gpu.run_1d(&k, 129).unwrap();
        gpu.run_2d(&k, 37, 17).unwrap();
        for bad in [0, usize::MAX, i32::MAX as usize + 1] {
            assert!(gpu.run_1d(&k, bad).is_err());
            assert!(gpu.run_2d(&k, 1, bad).is_err());
            assert!(gpu.run_2d(&k, bad, 1).is_err());
        }
        STATE.with_borrow(|s| {
            assert_eq!(s.ranges.len(), 2);
            for ((global, local), want) in s.ranges.iter().zip([&[129usize][..], &[37, 17][..]]) {
                assert_eq!(global.len(), want.len());
                assert!(local.iter().product::<usize>() <= group);
                for (((&g, &l), &n), lim) in global.iter().zip(local).zip(want).zip([x, y]) {
                    assert!((1..=lim).contains(&l));
                    assert_eq!(g, n.div_ceil(l) * l);
                }
            }
        });
        drop(k);
        drop(gpu);
        STATE.with_borrow(|s| assert_eq!(s.released, [KERNEL, PROGRAM, QUEUE, CONTEXT]));
    }
    let mut gpu = GpuContext::init_with_api(api(Fault::None)).unwrap();
    gpu.info.max_work_group = 0;
    let k = gpu.create_kernel("test").unwrap();
    assert!(gpu.run_1d(&k, 1).is_err());
    assert!(gpu.run_2d(&k, 1, 1).is_err());
    STATE.with_borrow(|s| assert!(s.ranges.is_empty()));
}

#[test]
fn transfers_and_dispatch_propagate_errors_and_release_resources() {
    let gpu = GpuContext::init_with_api(api(Fault::Dispatch)).unwrap();
    assert!(gpu.alloc_copy(&[1u32], 1 << 3).is_err());
    assert!(gpu.alloc_empty(usize::MAX, 0).is_err());
    let buf = gpu.alloc_copy(&[1u32], CL_MEM_READ_WRITE).unwrap();
    let k = gpu.create_kernel("test").unwrap();
    assert!(gpu.write_buf(&buf, &[0u32; 2]).unwrap_err().to_string().contains("undersized"));
    assert!(gpu.read_buf(&buf, &mut [0u32; 2]).unwrap_err().to_string().contains("undersized"));
    assert!(gpu.write_buf(&buf, &[[0u8; 0]; 4]).is_ok());
    for err in [
        gpu.write_buf(&buf, &[0u32]),
        gpu.read_buf(&buf, &mut [0u32]),
        gpu.set_arg_buf(&k, 0, &buf),
        gpu.set_arg_val(&k, 1, &0u32),
        gpu.finish(),
        gpu.run_1d(&k, 1),
        gpu.run_2d(&k, 1, 1),
    ] {
        assert!(err.unwrap_err().to_string().contains("-42"));
    }
    drop(k);
    drop(buf);
    drop(gpu);
    STATE.with_borrow(|s| assert_eq!(s.released, [KERNEL, BUFFER, PROGRAM, QUEUE, CONTEXT]));
    for kind in [BUFFER, KERNEL] {
        let gpu = GpuContext::init_with_api(api(Fault::HandleWithError(kind))).unwrap();
        if kind == BUFFER {
            assert!(gpu.alloc_empty(8, 0).is_err());
        } else {
            assert!(gpu.create_kernel("test").is_err());
        }
        drop(gpu);
        STATE.with_borrow(|s| assert_eq!(s.released, [kind, PROGRAM, QUEUE, CONTEXT]));
    }
}

#[test]
fn invalid_dispatches_fail_before_device_allocations() {
    let gpu = GpuContext::init_with_api(api(Fault::None)).unwrap();
    for n in [0, 8193, usize::MAX] {
        assert!(gpu.benchmark_matcher(n).is_err());
    }
    assert!(gpu.match_descriptors_128(&[0.; 127], &[0.; 128]).is_err());
    assert!(gpu.match_pairs_batch_128(&[vec![0.; 128]], &[(0, 1)]).is_err());
    assert!(gpu.match_pairs_batch_128(&[vec![0.; 129]], &[(0, 0)]).is_err());
    assert!(gpu
        .solve_patchmatch_view(&[], usize::MAX, 0, 1, 1., 0., 0., &[], usize::MAX, 0., 1., 1, 1, 1, 0, None)
        .is_err());
    for (w, h, n, step) in [
        (0, 1, 1, 0),
        (usize::MAX, 2, 1, 0),
        (i32::MAX as usize, 1, 1, 0),
        (1, 1, 0, 0),
        (1, 1, 1, usize::MAX),
        (1, 1, 1, i32::MAX as usize),
        (1, 2, 1, 0),
    ] {
        let result = gpu.splat_render_and_optionally_step(
            &[0.; 3],
            &mut vec![0.; n],
            &mut [0.; 1],
            &mut [0.; 3],
            &mut [0.; 3],
            &mut [0.; 3],
            &mut [0.; 1],
            &mut [0.; 1],
            &mut [0.; 1],
            &mut [0.; 1],
            &[0.; 9],
            &[0.; 3],
            1.,
            1.,
            1.,
            1.,
            w,
            h,
            Some(&[0.; 3]),
            step,
            0.01,
        );
        assert!(result.is_err());
    }
    STATE.with_borrow(|s| assert_eq!(s.created, [CONTEXT, QUEUE, PROGRAM]));
}
